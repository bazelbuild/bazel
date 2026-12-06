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

#include "src/main/native/latin1_jni_path.h"
#include "src/main/native/unix_jni.h"
#include "src/main/native/darwin/clone_worker_paths.h"

namespace blaze_jni {
static int ReadClonedBytes(int fd, char* buffer, size_t length, off_t offset) {
  size_t read = 0;
  while (read < length) {
    const ssize_t count = ::pread(fd, buffer + read, length - read, offset + read);
    if (count < 0 && errno == EINTR) continue;
    if (count < 0) return -1;
    if (count == 0) {
      errno = ESTALE;
      return -1;
    }
    read += count;
  }
  return 0;
}

// Never use a live source inode to merge two private clones with different bytes.
static int CheckClonedHardlink(int clone_root_fd, const std::string& first_path,
                               int clone_dir_fd, const char* second_name) {
  int parent = ::dup(clone_root_fd);
  if (parent < 0) return -1;
  size_t begin = 0;
  size_t separator;
  while ((separator = first_path.find('/', begin)) != std::string::npos) {
    int next = ::openat(parent, first_path.substr(begin, separator - begin).c_str(),
                        O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    const int error = errno;
    ::close(parent);
    if (next < 0) {
      errno = error;
      return -1;
    }
    parent = next;
    begin = separator + 1;
  }
  int first = ::openat(parent, first_path.c_str() + begin,
                       O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  const int first_error = errno;
  ::close(parent);
  if (first < 0) {
    errno = first_error;
    return -1;
  }
  int second = ::openat(clone_dir_fd, second_name,
                        O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  int error = 0;
  struct stat first_stat, second_stat;
  if (second < 0 || ::fstat(first, &first_stat) == -1 ||
      ::fstat(second, &second_stat) == -1) {
    error = errno;
  } else if (!S_ISREG(first_stat.st_mode) || !S_ISREG(second_stat.st_mode) ||
             first_stat.st_size != second_stat.st_size ||
             (first_stat.st_mode & 07777) != (second_stat.st_mode & 07777) ||
             first_stat.st_flags != second_stat.st_flags) {
    error = ESTALE;
  } else {
    std::vector<char> bytes(2 * 65536);
    for (off_t offset = 0; offset < first_stat.st_size;) {
      const size_t length = static_cast<size_t>(
          first_stat.st_size - offset < 65536 ? first_stat.st_size - offset : 65536);
      if (ReadClonedBytes(first, bytes.data(), length, offset) == -1 ||
          ReadClonedBytes(second, bytes.data() + 65536, length, offset) == -1) {
        error = errno;
        break;
      }
      if (memcmp(bytes.data(), bytes.data() + 65536, length) != 0) {
        error = ESTALE;
        break;
      }
      offset += length;
    }
  }
  if (second >= 0) ::close(second);
  ::close(first);
  if (error != 0) errno = error;
  return error == 0 ? 0 : -1;
}

// Directory cloning copies each hardlinked file to a separate inode. Restore
// links inside a private clone before it becomes a visible output tree.
static int RestoreClonedHardlinks(
    int source_fd, int clone_fd, int clone_root_fd, const std::string& prefix,
    std::map<std::pair<dev_t, ino_t>, std::string>* first_paths) {
  int listing_fd = ::dup(source_fd);
  if (listing_fd < 0) return -1;
  DIR* listing = ::fdopendir(listing_fd);
  if (listing == nullptr) {
    const int error = errno;
    ::close(listing_fd);
    errno = error;
    return -1;
  }
  mode_t original_mode = 0;
  bool checked_mode = false;
  bool changed_mode = false;
  int error = 0;
  errno = 0;
  while (struct dirent* entry = ::readdir(listing)) {
    const char* name = entry->d_name;
    if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) continue;
    struct stat source_stat, cloned_stat;
    if (::fstatat(source_fd, name, &source_stat, AT_SYMLINK_NOFOLLOW) == -1 ||
        ::fstatat(clone_fd, name, &cloned_stat, AT_SYMLINK_NOFOLLOW) == -1 ||
        (source_stat.st_mode & S_IFMT) != (cloned_stat.st_mode & S_IFMT)) {
      error = errno == 0 ? ESTALE : errno;
      break;
    }
    if (S_ISDIR(source_stat.st_mode)) {
      int source_child = ::openat(source_fd, name,
                                  O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
      int clone_child = ::openat(clone_fd, name,
                                 O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
      if (source_child < 0 || clone_child < 0) {
        error = errno;
      } else if (RestoreClonedHardlinks(
                     source_child, clone_child, clone_root_fd,
                     prefix + name + "/", first_paths) == -1) {
        error = errno;
      }
      if (source_child >= 0) ::close(source_child);
      if (clone_child >= 0) ::close(clone_child);
      if (error != 0) break;
    } else if (S_ISREG(source_stat.st_mode) && source_stat.st_nlink > 1) {
      const auto key = std::make_pair(source_stat.st_dev, source_stat.st_ino);
      auto [first, inserted] = first_paths->emplace(key, prefix + name);
      if (!inserted) {
        if (CheckClonedHardlink(clone_root_fd, first->second, clone_fd, name) == -1) {
          error = errno;
          break;
        }
        if (!checked_mode) {
          struct stat clone_dir_stat;
          if (::fstat(clone_fd, &clone_dir_stat) == -1) {
            error = errno;
            break;
          }
          original_mode = clone_dir_stat.st_mode & 07777;
          checked_mode = true;
          if (!(original_mode & S_IWUSR)) {
            if (::fchmod(clone_fd, original_mode | S_IWUSR) == -1) {
              error = errno;
              break;
            }
            changed_mode = true;
          }
        }
        if (::unlinkat(clone_fd, name, 0) == -1 ||
            ::linkat(clone_root_fd, first->second.c_str(), clone_fd, name, 0) == -1) {
          error = errno;
          break;
        }
      }
    }
    errno = 0;
  }
  if (error == 0) error = errno;
  if (changed_mode && ::fchmod(clone_fd, original_mode) == -1 && error == 0) {
    error = errno;
  }
  ::closedir(listing);
  if (error != 0) {
    errno = error;
    return -1;
  }
  return 0;
}

// The caller's private stage is not action-writable between this scan and rename.
// Reject external hardlinks; symlinks use the clone-and-validate path instead.
static int CheckPrivateStageTree(
    int directory, dev_t device,
    std::map<std::pair<dev_t, ino_t>, std::pair<nlink_t, nlink_t>>* links) {
  int listing_fd = ::dup(directory);
  if (listing_fd < 0) return -1;
  DIR* listing = ::fdopendir(listing_fd);
  if (listing == nullptr) {
    const int error = errno;
    ::close(listing_fd);
    errno = error;
    return -1;
  }
  int result = 0;
  errno = 0;
  while (struct dirent* entry = ::readdir(listing)) {
    const char* name = entry->d_name;
    if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) continue;
    struct stat stat;
    if (::fstatat(directory, name, &stat, AT_SYMLINK_NOFOLLOW) == -1) {
      result = -1;
      break;
    }
    if (stat.st_dev != device) {
      result = 1;
      break;
    }
    if (S_ISDIR(stat.st_mode)) {
      int child = ::openat(directory, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
      if (child < 0) {
        result = -1;
        break;
      }
      result = CheckPrivateStageTree(child, device, links);
      const int error = errno;
      ::close(child);
      errno = error;
      if (result != 0) break;
    } else if (S_ISREG(stat.st_mode)) {
      auto& count = (*links)[{stat.st_dev, stat.st_ino}];
      if (count.second == 0) count.first = stat.st_nlink;
      if (count.first != stat.st_nlink || ++count.second > count.first) {
        result = 1;
        break;
      }
    } else {
      result = 1;
      break;
    }
    errno = 0;
  }
  if (result == 0 && errno != 0) result = -1;
  const int error = errno;
  ::closedir(listing);
  errno = error;
  return result;
}

static bool SameSymlink(const struct stat& expected, const struct stat& current) {
  return S_ISLNK(current.st_mode) && expected.st_dev == current.st_dev &&
         expected.st_ino == current.st_ino && expected.st_size == current.st_size;
}

static int StageSymlinkOutput(int source_parent, const char* source_name,
                              const struct stat& expected, int target_parent,
                              const char* staged_name) {
  struct stat current;
  if (::fstatat(source_parent, source_name, &current, AT_SYMLINK_NOFOLLOW) == -1) return -1;
  if (!SameSymlink(expected, current)) {
    errno = ESTALE;
    return -1;
  }
  if (expected.st_size < 0 || expected.st_size >= PATH_MAX) {
    errno = ENAMETOOLONG;
    return -1;
  }
  std::vector<char> target(static_cast<size_t>(expected.st_size) + 1);
  const ssize_t length = ::readlinkat(source_parent, source_name, target.data(), target.size());
  if (length == -1) return -1;
  if (length != expected.st_size) {
    errno = ESTALE;
    return -1;
  }
  if (::fstatat(source_parent, source_name, &current, AT_SYMLINK_NOFOLLOW) == -1) return -1;
  if (!SameSymlink(expected, current)) {
    errno = ESTALE;
    return -1;
  }
  target[static_cast<size_t>(length)] = '\0';
  return ::symlinkat(target.data(), target_parent, staged_name);
}

static bool ExactOutputPath(JNIEnv* env, jstring original, const char* encoded) {
  const jsize length = env->GetStringLength(original);
  if (strlen(encoded) != static_cast<size_t>(length)) return false;
  const jchar* characters = env->GetStringChars(original, nullptr);
  if (characters == nullptr) return false;
  bool exact = true;
  for (jsize i = 0; i < length; ++i) {
    if (characters[i] != static_cast<unsigned char>(encoded[i])) {
      exact = false;
      break;
    }
  }
  env->ReleaseStringChars(original, characters);
  return exact;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_google_devtools_build_lib_sandbox_ContainedCopyingSandboxedSpawn_promotePrivateStagedOutput(
    JNIEnv* env, jclass, jstring stage_root, jstring source_relative,
    jstring host_exec_root, jstring target_relative) {
  JStringLatin1Holder stage_chars(env, stage_root);
  if (env->ExceptionCheck()) return JNI_FALSE;
  JStringLatin1Holder source_chars(env, source_relative);
  if (env->ExceptionCheck()) return JNI_FALSE;
  JStringLatin1Holder host_chars(env, host_exec_root);
  if (env->ExceptionCheck()) return JNI_FALSE;
  JStringLatin1Holder target_chars(env, target_relative);
  if (env->ExceptionCheck()) return JNI_FALSE;
  if (!ExactOutputPath(env, stage_root, stage_chars) ||
      !ExactOutputPath(env, source_relative, source_chars) ||
      !ExactOutputPath(env, host_exec_root, host_chars) ||
      !ExactOutputPath(env, target_relative, target_chars)) {
    if (!env->ExceptionCheck()) {
      PostNativePosixFilesException(env, EINVAL, "invalid output path encoding");
    }
    return JNI_FALSE;
  }

  std::string source_name;
  bool missing_parent = false;
  const int source_parent = OpenSandboxParent(
      stage_chars, source_chars, &source_name, /*create_missing=*/false, &missing_parent);
  if (source_parent < 0) {
    if (!missing_parent) PostNativePosixFilesException(env, errno, "open staged output parent");
    return JNI_FALSE;
  }
  int source_fd = -1;
  int target_parent = -1;
  auto finish = [&](jboolean result, int error, const char* operation) {
    if (target_parent >= 0) ::close(target_parent);
    if (source_fd >= 0) ::close(source_fd);
    ::close(source_parent);
    if (error != 0) PostNativePosixFilesException(env, error, operation);
    return result;
  };

  struct stat source_stat;
  if (::fstatat(source_parent, source_name.c_str(), &source_stat,
                AT_SYMLINK_NOFOLLOW) == -1) {
    const int error = errno;
    return finish(JNI_FALSE, error == ENOENT ? 0 : error, "stat staged output");
  }
  if (!S_ISDIR(source_stat.st_mode) &&
      (!S_ISREG(source_stat.st_mode) || source_stat.st_nlink != 1)) {
    return finish(JNI_FALSE, 0, "");
  }
  source_fd = ::openat(source_parent, source_name.c_str(),
                       O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC |
                           (S_ISDIR(source_stat.st_mode) ? O_DIRECTORY : 0));
  if (source_fd < 0) return finish(JNI_FALSE, errno, "open staged output");
  struct stat opened;
  if (::fstat(source_fd, &opened) == -1) {
    return finish(JNI_FALSE, errno, "stat opened staged output");
  }
  if (opened.st_dev != source_stat.st_dev || opened.st_ino != source_stat.st_ino ||
      (opened.st_mode & S_IFMT) != (source_stat.st_mode & S_IFMT) ||
      (S_ISREG(opened.st_mode) && opened.st_nlink != 1)) {
    return finish(JNI_FALSE, ESTALE, "staged output changed before promotion");
  }
  if (S_ISDIR(opened.st_mode)) {
    std::map<std::pair<dev_t, ino_t>, std::pair<nlink_t, nlink_t>> links;
    const int checked = CheckPrivateStageTree(source_fd, opened.st_dev, &links);
    if (checked == -1) return finish(JNI_FALSE, errno, "check private staged output tree");
    if (checked != 0) return finish(JNI_FALSE, 0, "");
    for (const auto& [inode, count] : links) {
      if (count.first != count.second) return finish(JNI_FALSE, 0, "");
    }
  }

  std::string target_name;
  target_parent = OpenSandboxParent(host_chars, target_chars, &target_name,
                                    /*create_missing=*/true);
  if (target_parent < 0) return finish(JNI_FALSE, errno, "open host output parent");
  if (source_name == target_name) {
    struct stat source_dir, target_dir;
    if (::fstat(source_parent, &source_dir) == -1 ||
        ::fstat(target_parent, &target_dir) == -1) {
      return finish(JNI_FALSE, errno, "stat promotion parents");
    }
    if (source_dir.st_dev == target_dir.st_dev && source_dir.st_ino == target_dir.st_ino) {
      return finish(JNI_FALSE, ESTALE, "staged output aliases host output");
    }
  }

  // The name must still identify the verified private inode before renameat publishes it.
  struct stat current;
  if (::fstatat(source_parent, source_name.c_str(), &current,
                AT_SYMLINK_NOFOLLOW) == -1) {
    return finish(JNI_FALSE, errno, "recheck staged output");
  }
  if (current.st_dev != opened.st_dev || current.st_ino != opened.st_ino ||
      (current.st_mode & S_IFMT) != (opened.st_mode & S_IFMT) ||
      (S_ISREG(current.st_mode) && current.st_nlink != 1)) {
    return finish(JNI_FALSE, ESTALE, "staged output changed before promotion");
  }

  if (::renameat(source_parent, source_name.c_str(), target_parent,
                 target_name.c_str()) == -1) {
    const int error = errno;
    if (error == EXDEV || error == EEXIST || error == ENOTEMPTY ||
        error == EISDIR || error == ENOTDIR) {
      return finish(JNI_FALSE, 0, "");
    }
    return finish(JNI_FALSE, error, "promote private staged output");
  }
  return finish(JNI_TRUE, 0, "");
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_google_devtools_build_lib_sandbox_ContainedCopyingSandboxedSpawn_movePromotedOutput(
    JNIEnv* env, jclass, jstring host_exec_root, jstring source_relative,
    jstring stage_root, jstring target_relative) {
  JStringLatin1Holder host_chars(env, host_exec_root);
  if (env->ExceptionCheck()) return JNI_FALSE;
  JStringLatin1Holder source_chars(env, source_relative);
  if (env->ExceptionCheck()) return JNI_FALSE;
  JStringLatin1Holder stage_chars(env, stage_root);
  if (env->ExceptionCheck()) return JNI_FALSE;
  JStringLatin1Holder target_chars(env, target_relative);
  if (env->ExceptionCheck()) return JNI_FALSE;
  if (!ExactOutputPath(env, host_exec_root, host_chars) ||
      !ExactOutputPath(env, source_relative, source_chars) ||
      !ExactOutputPath(env, stage_root, stage_chars) ||
      !ExactOutputPath(env, target_relative, target_chars)) {
    if (!env->ExceptionCheck()) {
      PostNativePosixFilesException(env, EINVAL, "invalid output path encoding");
    }
    return JNI_FALSE;
  }

  std::string source_name;
  bool missing_parent = false;
  int source_parent = OpenSandboxParent(
      host_chars, source_chars, &source_name, /*create_missing=*/false, &missing_parent);
  if (source_parent < 0) {
    if (missing_parent) return JNI_FALSE;
    PostNativePosixFilesException(env, errno, "open promoted output parent");
    return JNI_FALSE;
  }
  std::string target_name;
  int target_parent = OpenSandboxParent(
      stage_chars, target_chars, &target_name, /*create_missing=*/true);
  if (target_parent < 0) {
    int error = errno;
    ::close(source_parent);
    PostNativePosixFilesException(env, error, "open rolled-back output parent");
    return JNI_FALSE;
  }
  int result = ::renameatx_np(
      source_parent, source_name.c_str(), target_parent, target_name.c_str(), RENAME_EXCL);
  int error = errno;
  ::close(target_parent);
  ::close(source_parent);
  if (result == -1 && error != ENOENT) {
    PostNativePosixFilesException(env, error, "move promoted output out of host execroot");
  }
  return result == 0 ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_google_devtools_build_lib_sandbox_ContainedCopyingSandboxedSpawn_moveClonedOutput(
    JNIEnv* env, jclass, jstring sandbox_exec_root, jstring source_relative,
    jstring host_exec_root, jstring target_relative) {
  JStringLatin1Holder sandbox_chars(env, sandbox_exec_root);
  if (env->ExceptionCheck()) return JNI_FALSE;
  JStringLatin1Holder source_chars(env, source_relative);
  if (env->ExceptionCheck()) return JNI_FALSE;
  JStringLatin1Holder host_chars(env, host_exec_root);
  if (env->ExceptionCheck()) return JNI_FALSE;
  JStringLatin1Holder target_chars(env, target_relative);
  if (env->ExceptionCheck()) return JNI_FALSE;
  if (!ExactOutputPath(env, sandbox_exec_root, sandbox_chars) ||
      !ExactOutputPath(env, source_relative, source_chars) ||
      !ExactOutputPath(env, host_exec_root, host_chars) ||
      !ExactOutputPath(env, target_relative, target_chars)) {
    if (!env->ExceptionCheck()) {
      PostNativePosixFilesException(env, EINVAL, "invalid output path encoding");
    }
    return JNI_FALSE;
  }

  std::string source_name;
  bool missing_source_parent = false;
  const int source_parent = OpenSandboxParent(
      sandbox_chars, source_chars, &source_name, /*create_missing=*/false,
      &missing_source_parent);
  if (source_parent < 0) {
    if (missing_source_parent) return JNI_FALSE;
    PostNativePosixFilesException(env, errno, "open cloned sandbox output parent");
    return JNI_FALSE;
  }
  int target_parent = -1;
  int source_fd = -1;
  std::string staged_name;
  bool staged_created = false;
  auto finish = [&](int error, const char* operation) {
    if (staged_created && target_parent >= 0) {
      DeleteSandboxEntry(target_parent, staged_name.c_str());
    }
    if (source_fd >= 0) ::close(source_fd);
    if (target_parent >= 0) ::close(target_parent);
    ::close(source_parent);
    if (error != 0) PostNativePosixFilesException(env, error, operation);
    return error == 0 ? JNI_TRUE : JNI_FALSE;
  };

  struct stat source_stat;
  if (::fstatat(source_parent, source_name.c_str(), &source_stat,
                AT_SYMLINK_NOFOLLOW) == -1) {
    const int error = errno;
    if (error == ENOENT) {
      ::close(source_parent);
      return JNI_FALSE;
    }
    return finish(error, "stat cloned sandbox output");
  }
  if (!S_ISREG(source_stat.st_mode) && !S_ISDIR(source_stat.st_mode) &&
      !S_ISLNK(source_stat.st_mode)) {
    return finish(EINVAL, "unsupported cloned sandbox output type");
  }

  std::string target_name;
  target_parent = OpenSandboxParent(host_chars, target_chars, &target_name,
                                    /*create_missing=*/true);
  if (target_parent < 0) {
    return finish(errno, "open host output parent");
  }

  struct stat source_dir, target_dir;
  if (::fstat(source_parent, &source_dir) == -1 ||
      ::fstat(target_parent, &target_dir) == -1) {
    return finish(errno, "stat output parents");
  }
  if (source_name == target_name && source_dir.st_dev == target_dir.st_dev &&
      source_dir.st_ino == target_dir.st_ino) {
    return finish(0, "");
  }

  auto sourceSymlinkUnchanged = [&]() {
    if (!S_ISLNK(source_stat.st_mode)) return true;
    struct stat current;
    if (::fstatat(source_parent, source_name.c_str(), &current,
                  AT_SYMLINK_NOFOLLOW) == -1) return false;
    if (SameSymlink(source_stat, current)) return true;
    errno = ESTALE;
    return false;
  };

  if (S_ISREG(source_stat.st_mode) || S_ISDIR(source_stat.st_mode)) {
    source_fd = ::openat(source_parent, source_name.c_str(),
                         O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (source_fd < 0) return finish(errno, "open cloned sandbox output");
    struct stat opened;
    if (::fstat(source_fd, &opened) == -1) {
      return finish(errno, "stat opened cloned sandbox output");
    }
    if (opened.st_dev != source_stat.st_dev || opened.st_ino != source_stat.st_ino ||
        (opened.st_mode & S_IFMT) != (source_stat.st_mode & S_IFMT)) {
      return finish(ESTALE, "cloned sandbox output changed type");
    }
    bool cloned = false;
    for (int attempt = 0; attempt < 16; ++attempt) {
      staged_name = ".bazel-clone-output-" + std::to_string(::getpid()) + "-" +
                    std::to_string(::arc4random());
      if (::fclonefileat(source_fd, target_parent, staged_name.c_str(),
                         CLONE_NOFOLLOW_ANY | CLONE_RESOLVE_BENEATH) == 0) {
        staged_created = true;
        cloned = true;
        break;
      }
      if (errno != EEXIST) {
        staged_created = true;
        return finish(errno, "clone sandbox output for promotion");
      }
      staged_name.clear();
    }
    if (!cloned) return finish(EEXIST, "reserve cloned sandbox output name");
    if (S_ISDIR(source_stat.st_mode)) {
      int cloned_fd = ::openat(target_parent, staged_name.c_str(),
                               O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
      if (cloned_fd < 0) return finish(errno, "open cloned output directory");
      std::map<std::pair<dev_t, ino_t>, std::string> first_paths;
      int repaired = RestoreClonedHardlinks(source_fd, cloned_fd, cloned_fd, "", &first_paths);
      const int repair_error = errno;
      ::close(cloned_fd);
      if (repaired == -1) return finish(repair_error, "restore cloned output hardlinks");
    }
  } else {
    bool staged = false;
    for (int attempt = 0; attempt < 16; ++attempt) {
      staged_name = ".bazel-clone-output-" + std::to_string(::getpid()) + "-" +
                    std::to_string(::arc4random());
      if (StageSymlinkOutput(source_parent, source_name.c_str(), source_stat,
                             target_parent, staged_name.c_str()) == 0) {
        staged_created = true;
        staged = true;
        break;
      }
      if (errno != EEXIST) return finish(errno, "stage cloned sandbox output symlink");
      staged_name.clear();
    }
    if (!staged) return finish(EEXIST, "reserve cloned sandbox output symlink name");
  }

  // Only the host-side staged entry can be published, even if a symlink source
  // is replaced by a writable file or directory after its initial stat.
  if (!sourceSymlinkUnchanged()) {
    return finish(errno, "cloned sandbox output symlink changed before promotion");
  }
  int result = ::renameat(target_parent, staged_name.c_str(), target_parent,
                          target_name.c_str());
  int error = errno;
  // Only a destination type conflict requires deleting the old output.
  // In particular, EXDEV must never remove it or fall back to copying bytes.
  if (result == -1) {
    if (error != EEXIST && error != ENOTEMPTY && error != EISDIR &&
        error != ENOTDIR) {
      return finish(error, "rename cloned sandbox output");
    }
    if (DeleteSandboxEntry(target_parent, target_name.c_str()) == -1) {
      return finish(errno, "delete existing host output");
    }
    if (!sourceSymlinkUnchanged()) {
      return finish(errno, "cloned sandbox output symlink changed before retry");
    }
    if (::renameat(target_parent, staged_name.c_str(), target_parent,
                   target_name.c_str()) == -1) {
      return finish(errno, "rename cloned sandbox output");
    }
  }
  if (!staged_name.empty()) {
    staged_created = false;
    staged_name.clear();
    // The output is already published. A read-only sandbox parent may prevent
    // removing its source; sandbox teardown can retry, but must not lose the
    // newly published output (or fail before Java validates its symlinks).
    if (sourceSymlinkUnchanged()) {
      DeleteSandboxEntry(source_parent, source_name.c_str());
    }
  }
  return finish(0, "");
}
}  // namespace blaze_jni
