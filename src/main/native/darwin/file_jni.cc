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

#include <errno.h>
#include <fcntl.h>
#include <jni.h>
#include <stdlib.h>
#include <string.h>
#include <sys/clonefile.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/syslimits.h>
#include <sys/types.h>
#include <sys/xattr.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <deque>
#include <string>
#include <utility>
#include <vector>

#include "src/main/native/darwin/clone_worker_paths.h"
#include "src/main/native/latin1_jni_path.h"
#include "src/main/native/unix_jni.h"

namespace blaze_jni {

// JNI path holders map unrepresentable characters to '?'; verified paths and raw
// link text must instead be passed to POSIX losslessly.
static bool ValidSandboxString(JNIEnv* env, jstring value) {
  const jsize length = env->GetStringLength(value);
  if (length == 0) return false;
  const jchar* chars = env->GetStringChars(value, nullptr);
  if (chars == nullptr) return false;
  bool valid = true;
  for (jsize i = 0; i < length; ++i) {
    if (chars[i] == 0 || chars[i] > 0xff) {
      valid = false;
      break;
    }
  }
  env->ReleaseStringChars(value, chars);
  return valid;
}

static bool ValidSandboxPath(const std::string& path, bool absolute) {
  if (path.empty() || (path.front() == '/') != absolute) return false;
  size_t start = absolute ? 1 : 0;
  if (start == path.size()) return false;
  for (; start <= path.size();) {
    const size_t end = path.find('/', start);
    const std::string component = path.substr(start, end - start);
    if (component.empty() || component == "." || component == "..") return false;
    if (end == std::string::npos) break;
    start = end + 1;
  }
  return true;
}

class SourceFd {
 public:
  explicit SourceFd(int fd = -1) : fd_(fd) {}
  ~SourceFd() { if (fd_ >= 0) ::close(fd_); }
  SourceFd(const SourceFd&) = delete;
  SourceFd& operator=(const SourceFd&) = delete;
  SourceFd(SourceFd&& other) noexcept : fd_(other.release()) {}
  SourceFd& operator=(SourceFd&& other) noexcept {
    if (this != &other) {
      if (fd_ >= 0) ::close(fd_);
      fd_ = other.release();
    }
    return *this;
  }
  int get() const { return fd_; }
  int release() { return std::exchange(fd_, -1); }

 private:
  int fd_;
};

struct SourcePathStep {
  std::string name;
  std::string link_text;
  dev_t dev;
  ino_t ino;
  mode_t mode;
  timespec ctime;
  timespec mtime;
  off_t size;
};

static SourcePathStep SourceStep(const std::string& name, const struct stat& st,
                                 const std::string& text = "") {
  return {name, text, st.st_dev, st.st_ino, st.st_mode,
          st.st_ctimespec, st.st_mtimespec, st.st_size};
}

static bool SameSourceStep(const SourcePathStep& a, const SourcePathStep& b) {
  return a.name == b.name && a.link_text == b.link_text && a.dev == b.dev &&
         a.ino == b.ino && a.mode == b.mode && a.size == b.size &&
         a.ctime.tv_sec == b.ctime.tv_sec && a.ctime.tv_nsec == b.ctime.tv_nsec &&
         a.mtime.tv_sec == b.mtime.tv_sec && a.mtime.tv_nsec == b.mtime.tv_nsec;
}

static bool SameSourceParentStep(const SourcePathStep& a, const SourcePathStep& b) {
  // Creating an unrelated sibling changes a directory's size and timestamps, not its identity.
  // Keep full stamps for links, whose text must remain unchanged throughout the walk.
  if (S_ISDIR(a.mode) && S_ISDIR(b.mode)) {
    return a.name == b.name && a.dev == b.dev && a.ino == b.ino && a.mode == b.mode;
  }
  return SameSourceStep(a, b);
}

static bool SourceDirWithinRoot(int fd, const std::string& root) {
  char path[PATH_MAX];
  if (::fcntl(fd, F_GETPATH, path) == -1) return false;
  const size_t length = root.size();
  return strcmp(path, root.c_str()) == 0 ||
         (strncmp(path, root.c_str(), length) == 0 && path[length] == '/');
}

static int OpenVerifiedSourceRoot(const std::string& root) {
  SourceFd fd(::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
  if (fd.get() < 0) return -1;
  char physical_root[PATH_MAX];
  if (::fcntl(fd.get(), F_GETPATH, physical_root) == -1) return -1;
  if (root != physical_root) {
    errno = ESTALE;
    return -1;
  }
  return fd.release();
}

// Walk only source parents, with every directory opened no-follow relative to a
// pinned descriptor. Link text is interpreted relative to its containing directory.
static int OpenRelativeSourceParent(int root_fd, const std::string& root,
                                    const std::string& relative, std::string* basename,
                                    std::vector<SourcePathStep>* steps) {
  constexpr size_t kMaxSourceComponents = 256;
  constexpr int kMaxSourceLinks = 40;
  if (relative.size() >= PATH_MAX) {
    errno = ENAMETOOLONG;
    return -1;
  }
  std::deque<std::string> pending;
  auto prepend = [&](const std::string& text) {
    std::vector<std::string> parts;
    for (size_t start = 0; start < text.size();) {
      const size_t end = text.find('/', start);
      const std::string part = text.substr(start, end - start);
      if (!part.empty() && part != ".") parts.push_back(part);
      if (end == std::string::npos) break;
      start = end + 1;
    }
    for (auto it = parts.rbegin(); it != parts.rend(); ++it) pending.push_front(*it);
  };
  prepend(relative);
  std::vector<SourceFd> dirs;
  std::vector<size_t> dir_lengths;
  dirs.emplace_back(::dup(root_fd));
  if (dirs.back().get() < 0) return -1;
  dir_lengths.push_back(0);
  auto fail = [&](int error) {
    dirs.clear();
    errno = error;
    return -1;
  };
  struct stat root_stat;
  if (::fstat(root_fd, &root_stat) == -1) return fail(errno);
  steps->clear();
  steps->push_back(SourceStep("", root_stat));
  int links = 0;
  size_t prefix_bytes = 0;
  size_t walked = 0;
  while (pending.size() > 1) {
    size_t bytes = prefix_bytes;
    for (const auto& part : pending) bytes += part.size() + 1;
    if (dirs.size() + pending.size() > kMaxSourceComponents || bytes >= PATH_MAX ||
        ++walked > kMaxSourceComponents * 4) {
      return fail(ENAMETOOLONG);
    }
    if (!SourceDirWithinRoot(dirs.back().get(), root)) return fail(ESTALE);
    std::string part = std::move(pending.front());
    pending.pop_front();
    if (part == "..") {
      if (dirs.size() == 1) return fail(EPERM);
      prefix_bytes -= dir_lengths.back();
      dir_lengths.pop_back();
      dirs.pop_back();
      continue;
    }
    struct stat entry;
    if (::fstatat(dirs.back().get(), part.c_str(), &entry, AT_SYMLINK_NOFOLLOW) == -1) {
      return fail(errno);
    }
    if (S_ISLNK(entry.st_mode)) {
      if (++links > kMaxSourceLinks) return fail(ELOOP);
      char text[PATH_MAX];
      ssize_t length;
      do {
        length = ::readlinkat(dirs.back().get(), part.c_str(), text, sizeof(text));
      } while (length == -1 && errno == EINTR);
      if (length < 0) return fail(errno);
      if (length == 0 || length >= PATH_MAX) return fail(ENAMETOOLONG);
      const std::string link(text, length);
      if (link.front() == '/' || link.find('\0') != std::string::npos) return fail(EPERM);
      struct stat after;
      if (::fstatat(dirs.back().get(), part.c_str(), &after, AT_SYMLINK_NOFOLLOW) == -1) {
        return fail(errno);
      }
      if (!SameSourceStep(SourceStep(part, entry, link), SourceStep(part, after, link))) {
        return fail(ESTALE);
      }
      steps->push_back(SourceStep(part, after, link));
      prepend(link);
      continue;
    }
    SourceFd child(::openat(dirs.back().get(), part.c_str(),
                            O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    if (child.get() < 0) return fail(errno);
    struct stat opened;
    if (::fstat(child.get(), &opened) == -1) return fail(errno);
    if (!SameSourceParentStep(SourceStep(part, entry), SourceStep(part, opened))) {
      return fail(ESTALE);
    }
    if (!SourceDirWithinRoot(child.get(), root)) return fail(ESTALE);
    steps->push_back(SourceStep(part, opened));
    dir_lengths.push_back(part.size() + 1);
    prefix_bytes += dir_lengths.back();
    dirs.push_back(std::move(child));
  }
  if (pending.empty() || pending.front() == ".." ||
      prefix_bytes + pending.front().size() >= PATH_MAX ||
      !SourceDirWithinRoot(dirs.back().get(), root)) return fail(ESTALE);
  *basename = pending.front();
  return dirs.back().release();
}

static bool SourceParentStillMatches(int root_fd, const std::string& root,
                                     const std::string& relative, int parent_fd,
                                     const std::string& basename,
                                     const std::vector<SourcePathStep>& steps) {
  if (!SourceDirWithinRoot(root_fd, root) ||
      !SourceDirWithinRoot(parent_fd, root)) return false;
  std::string again_name;
  std::vector<SourcePathStep> again_steps;
  SourceFd again(OpenRelativeSourceParent(root_fd, root, relative, &again_name,
                                          &again_steps));
  if (again.get() < 0 || again_name != basename || again_steps.size() != steps.size()) {
    return false;
  }
  for (size_t i = 0; i < steps.size(); ++i) {
    if (!SameSourceParentStep(steps[i], again_steps[i])) return false;
  }
  struct stat a, b;
  return ::fstat(parent_fd, &a) == 0 && ::fstat(again.get(), &b) == 0 &&
         a.st_dev == b.st_dev && a.st_ino == b.st_ino &&
         SourceDirWithinRoot(parent_fd, root);
}

extern "C" JNIEXPORT void JNICALL
Java_com_google_devtools_build_lib_unix_NativePosixFiles_clonefile(
    JNIEnv* env, jclass clazz, jstring source, jstring target) {
  JStringLatin1Holder source_chars(env, source);
  if (env->ExceptionCheck()) {
    return;
  }
  JStringLatin1Holder target_chars(env, target);
  if (env->ExceptionCheck()) {
    return;
  }
  int result;
  do {
    result = ::clonefile(source_chars, target_chars, 0);
  } while (result == -1 && errno == EINTR);
  if (result == -1) {
    PostNativePosixFilesException(
        env, errno,
        std::string("clonefile(") + static_cast<const char*>(source_chars) +
            ", " + static_cast<const char*>(target_chars) + ")");
  }
}

extern "C" JNIEXPORT void JNICALL
Java_com_google_devtools_build_lib_unix_NativePosixFiles_symlinkIntoVerified(
    JNIEnv* env, jclass, jstring sandbox_root, jstring target_relative,
    jstring raw_link_text) {
  if (sandbox_root == nullptr || target_relative == nullptr || raw_link_text == nullptr) {
    PostNativePosixFilesException(env, EINVAL, "invalid sandbox symlink arguments");
    return;
  }
  if (!ValidSandboxString(env, sandbox_root) ||
      !ValidSandboxString(env, target_relative) ||
      !ValidSandboxString(env, raw_link_text)) {
    if (!env->ExceptionCheck()) {
      PostNativePosixFilesException(env, EINVAL, "invalid sandbox symlink text or path");
    }
    return;
  }
  JStringLatin1Holder root_chars(env, sandbox_root);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder target_chars(env, target_relative);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder link_chars(env, raw_link_text);
  if (env->ExceptionCheck()) return;

  if (!ValidSandboxPath(std::string(root_chars), true) ||
      !ValidSandboxPath(std::string(target_chars), false)) {
    PostNativePosixFilesException(env, EINVAL, "invalid sandbox symlink destination");
    return;
  }

  std::string target_name;
  const int parent = OpenSandboxParent(root_chars, target_chars, &target_name);
  if (parent < 0) {
    PostNativePosixFilesException(env, errno, "open sandbox symlink destination parent");
    return;
  }
  // The link text is never interpreted here; symlinkat creates a new entry or fails with EEXIST.
  const int result = ::symlinkat(link_chars, parent, target_name.c_str());
  const int error = errno;
  ::close(parent);
  if (result == -1) {
    PostNativePosixFilesException(env, error, "create sandbox symlink");
  }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_google_devtools_build_lib_unix_NativePosixFiles_readlinkRawIntoVerifiedSourceRoot(
    JNIEnv* env, jclass, jstring source_root, jstring source_relative) {
  if (source_root == nullptr || source_relative == nullptr) {
    PostNativePosixFilesException(env, EINVAL, "invalid verified readlink arguments");
    return nullptr;
  }
  if (!ValidSandboxString(env, source_root) ||
      !ValidSandboxString(env, source_relative)) {
    if (!env->ExceptionCheck()) {
      PostNativePosixFilesException(env, EINVAL, "invalid verified readlink path encoding");
    }
    return nullptr;
  }
  JStringLatin1Holder root_chars(env, source_root);
  if (env->ExceptionCheck()) return nullptr;
  JStringLatin1Holder relative_chars(env, source_relative);
  if (env->ExceptionCheck()) return nullptr;
  if (!ValidSandboxPath(std::string(root_chars), true) ||
      !ValidSandboxPath(std::string(relative_chars), false)) {
    PostNativePosixFilesException(env, EINVAL, "invalid verified readlink source path");
    return nullptr;
  }

  const std::string root_path(root_chars);
  const std::string relative_path(relative_chars);
  SourceFd root(OpenVerifiedSourceRoot(root_path));
  if (root.get() < 0) {
    PostNativePosixFilesException(env, errno, "open verified readlink source root");
    return nullptr;
  }
  std::string source_name;
  std::vector<SourcePathStep> steps;
  SourceFd parent(OpenRelativeSourceParent(root.get(), root_path, relative_path,
                                            &source_name, &steps));
  if (parent.get() < 0) {
    PostNativePosixFilesException(env, errno, "open verified readlink source parent");
    return nullptr;
  }
  struct stat before, after;
  if (::fstatat(parent.get(), source_name.c_str(), &before, AT_SYMLINK_NOFOLLOW) == -1) {
    PostNativePosixFilesException(env, errno, "inspect verified source symlink");
    return nullptr;
  }
  char link_text[PATH_MAX + 1];
  ssize_t length;
  do {
    length = ::readlinkat(parent.get(), source_name.c_str(), link_text, PATH_MAX);
  } while (length == -1 && errno == EINTR);
  const int error = errno;
  if (length == -1) {
    if (error != EINVAL) {
      PostNativePosixFilesException(env, error, "read verified source symlink");
    }
    return nullptr;
  }
  if (length == PATH_MAX) {
    PostNativePosixFilesException(env, ENAMETOOLONG, "read verified source symlink");
    return nullptr;
  }
  if (::fstatat(parent.get(), source_name.c_str(), &after, AT_SYMLINK_NOFOLLOW) == -1 ||
      !S_ISLNK(after.st_mode) ||
      !SameSourceStep(SourceStep(source_name, before), SourceStep(source_name, after)) ||
      !SourceParentStillMatches(root.get(), root_path, relative_path, parent.get(),
                                source_name, steps)) {
    PostNativePosixFilesException(env, ESTALE, "verified readlink source changed");
    return nullptr;
  }
  link_text[length] = '\0';
  return NewStringLatin1(env, link_text);
}

extern "C" JNIEXPORT void JNICALL
Java_com_google_devtools_build_lib_unix_NativePosixFiles_clonefileIntoVerified(
    JNIEnv* env, jclass, jstring source, jstring sandbox_root,
    jstring target_relative, jlongArray expected) {
  if (source == nullptr || sandbox_root == nullptr || target_relative == nullptr ||
      expected == nullptr || env->GetArrayLength(expected) != 6) {
    PostNativePosixFilesException(env, EINVAL, "invalid verified clone arguments");
    return;
  }
  if (!ValidSandboxString(env, source) || !ValidSandboxString(env, sandbox_root) ||
      !ValidSandboxString(env, target_relative)) {
    if (!env->ExceptionCheck()) {
      PostNativePosixFilesException(env, EINVAL, "invalid verified clone path encoding");
    }
    return;
  }
  jlong identity[6];
  env->GetLongArrayRegion(expected, 0, 6, identity);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder source_chars(env, source);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder root_chars(env, sandbox_root);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder target_chars(env, target_relative);
  if (env->ExceptionCheck()) return;

  auto valid_path = [](const std::string& path, bool absolute) {
    if (path.empty() || (path.front() == '/') != absolute) return false;
    size_t start = absolute ? 1 : 0;
    if (start == path.size()) return false;
    for (; start <= path.size();) {
      const size_t end = path.find('/', start);
      const std::string component = path.substr(start, end - start);
      if (component.empty() || component == "." || component == "..") return false;
      if (end == std::string::npos) break;
      start = end + 1;
    }
    return true;
  };
  const std::string root(root_chars);
  const std::string relative(target_chars);
  if (!valid_path(root, true) || !valid_path(relative, false)) {
    PostNativePosixFilesException(env, EINVAL, "invalid verified clone root or target");
    return;
  }

  const int source_fd = ::open(source_chars, O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW);
  if (source_fd < 0) {
    PostNativePosixFilesException(env, errno, "open verified clone source");
    return;
  }
  int target_parent = -1;
  auto finish = [&](int error, const char* operation) {
    if (target_parent >= 0) ::close(target_parent);
    ::close(source_fd);
    if (error != 0) PostNativePosixFilesException(env, error, operation);
  };
  auto source_matches = [&]() {
    struct stat actual;
    if (::fstat(source_fd, &actual) == -1) return false;
    return (S_ISREG(actual.st_mode) || S_ISDIR(actual.st_mode)) &&
           static_cast<jlong>(actual.st_dev) == identity[0] &&
           static_cast<jlong>(actual.st_ino) == identity[1] &&
           static_cast<jlong>(actual.st_mode) == identity[2] &&
           static_cast<jlong>(actual.st_mtimespec.tv_sec) * 1000000000LL +
                   actual.st_mtimespec.tv_nsec == identity[3] &&
           static_cast<jlong>(actual.st_ctimespec.tv_sec) * 1000000000LL +
                   actual.st_ctimespec.tv_nsec == identity[4] &&
           static_cast<jlong>(actual.st_size) == identity[5];
  };
  if (!source_matches()) {
    finish(ESTALE, "verified clone source changed before open");
    return;
  }
  std::string target_name;
  target_parent = OpenSandboxParent(root_chars, target_chars, &target_name);
  if (target_parent < 0) {
    finish(errno, "open verified clone destination parent");
    return;
  }
  struct stat existing;
  if (::fstatat(target_parent, target_name.c_str(), &existing,
                AT_SYMLINK_NOFOLLOW) == 0) {
    finish(EEXIST, "verified clone destination already exists");
    return;
  }
  if (errno != ENOENT) {
    finish(errno, "inspect verified clone destination");
    return;
  }
  if (!source_matches()) {
    finish(ESTALE, "verified clone source changed before copy");
    return;
  }
  if (::fclonefileat(source_fd, target_parent, target_name.c_str(), 0) == -1) {
    finish(errno, "clone verified source into sandbox");
    return;
  }
  if (!source_matches()) {
    finish(ESTALE, "verified clone source changed during copy");
    return;
  }
  finish(0, "");
}

extern "C" JNIEXPORT void JNICALL
Java_com_google_devtools_build_lib_unix_NativePosixFiles_clonefileIntoVerifiedSourceRoot(
    JNIEnv* env, jclass, jstring source_root, jstring source_relative,
    jstring sandbox_root, jstring target_relative, jlongArray expected) {
  if (source_root == nullptr || source_relative == nullptr ||
      sandbox_root == nullptr || target_relative == nullptr ||
      expected == nullptr || env->GetArrayLength(expected) != 6) {
    PostNativePosixFilesException(env, EINVAL, "invalid verified clone arguments");
    return;
  }
  if (!ValidSandboxString(env, source_root) ||
      !ValidSandboxString(env, source_relative) ||
      !ValidSandboxString(env, sandbox_root) ||
      !ValidSandboxString(env, target_relative)) {
    if (!env->ExceptionCheck()) {
      PostNativePosixFilesException(env, EINVAL, "invalid verified clone path encoding");
    }
    return;
  }
  jlong identity[6];
  env->GetLongArrayRegion(expected, 0, 6, identity);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder source_root_chars(env, source_root);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder source_chars(env, source_relative);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder sandbox_chars(env, sandbox_root);
  if (env->ExceptionCheck()) return;
  JStringLatin1Holder target_chars(env, target_relative);
  if (env->ExceptionCheck()) return;

  auto valid_path = [](const std::string& path, bool absolute) {
    if (path.empty() || (path.front() == '/') != absolute) return false;
    size_t start = absolute ? 1 : 0;
    if (start == path.size()) return false;
    for (; start <= path.size();) {
      const size_t end = path.find('/', start);
      const std::string component = path.substr(start, end - start);
      if (component.empty() || component == "." || component == "..") return false;
      if (end == std::string::npos) break;
      start = end + 1;
    }
    return true;
  };
  const std::string source_root_path(source_root_chars);
  const std::string source_path(source_chars);
  const std::string sandbox_path(sandbox_chars);
  const std::string target_path(target_chars);
  if (source_root_path.size() != static_cast<size_t>(env->GetStringLength(source_root)) ||
      source_path.size() != static_cast<size_t>(env->GetStringLength(source_relative)) ||
      sandbox_path.size() != static_cast<size_t>(env->GetStringLength(sandbox_root)) ||
      target_path.size() != static_cast<size_t>(env->GetStringLength(target_relative)) ||
      !valid_path(source_root_path, true) || !valid_path(source_path, false) ||
      !valid_path(sandbox_path, true) || !valid_path(target_path, false)) {
    PostNativePosixFilesException(env, EINVAL, "invalid verified clone path");
    return;
  }

  SourceFd source_root_fd(OpenVerifiedSourceRoot(source_root_path));
  if (source_root_fd.get() < 0) {
    PostNativePosixFilesException(env, errno, "open verified clone source root");
    return;
  }
  std::string source_name;
  std::vector<SourcePathStep> source_steps;
  SourceFd source_parent(OpenRelativeSourceParent(source_root_fd.get(), source_root_path,
                                                  source_path, &source_name, &source_steps));
  if (source_parent.get() < 0) {
    PostNativePosixFilesException(env, errno, "open verified clone source parent");
    return;
  }
  int source_fd = -1;
  int target_parent = -1;
  auto finish = [&](int error, const char* operation) {
    if (target_parent >= 0) ::close(target_parent);
    if (source_fd >= 0) ::close(source_fd);
    if (error != 0) PostNativePosixFilesException(env, error, operation);
  };
  source_fd = ::openat(source_parent.get(), source_name.c_str(),
                       O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW);
  if (source_fd < 0) {
    finish(errno, "open verified clone source");
    return;
  }
  auto source_matches = [&]() {
    struct stat actual;
    if (::fstat(source_fd, &actual) == -1) return false;
    return (S_ISREG(actual.st_mode) || S_ISDIR(actual.st_mode)) &&
           static_cast<jlong>(actual.st_dev) == identity[0] &&
           static_cast<jlong>(actual.st_ino) == identity[1] &&
           static_cast<jlong>(actual.st_mode) == identity[2] &&
           static_cast<jlong>(actual.st_mtimespec.tv_sec) * 1000000000LL +
                   actual.st_mtimespec.tv_nsec == identity[3] &&
           static_cast<jlong>(actual.st_ctimespec.tv_sec) * 1000000000LL +
                   actual.st_ctimespec.tv_nsec == identity[4] &&
           static_cast<jlong>(actual.st_size) == identity[5];
  };
  auto source_path_matches = [&]() {
    struct stat entry, opened;
    return SourceParentStillMatches(source_root_fd.get(), source_root_path, source_path,
                                    source_parent.get(), source_name, source_steps) &&
           ::fstatat(source_parent.get(), source_name.c_str(), &entry,
                     AT_SYMLINK_NOFOLLOW) == 0 &&
           ::fstat(source_fd, &opened) == 0 &&
           SameSourceStep(SourceStep(source_name, entry), SourceStep(source_name, opened));
  };
  if (!source_matches() || !source_path_matches()) {
    finish(ESTALE, "verified clone source changed before open");
    return;
  }
  std::string target_name;
  target_parent = OpenSandboxParent(sandbox_chars, target_chars, &target_name);
  if (target_parent < 0) {
    finish(errno, "open verified clone destination parent");
    return;
  }
  struct stat existing;
  if (::fstatat(target_parent, target_name.c_str(), &existing,
                AT_SYMLINK_NOFOLLOW) == 0) {
    finish(EEXIST, "verified clone destination already exists");
    return;
  }
  if (errno != ENOENT) {
    finish(errno, "inspect verified clone destination");
    return;
  }
  if (!source_matches() || !source_path_matches()) {
    finish(ESTALE, "verified clone source changed before copy");
    return;
  }
  if (::fclonefileat(source_fd, target_parent, target_name.c_str(), 0) == -1) {
    finish(errno, "clone verified source into sandbox");
    return;
  }
  if (!source_matches() || !source_path_matches()) {
    finish(ESTALE, "verified clone source changed during copy");
    return;
  }
  finish(0, "");
}

using std::string;

// See unix_jni.h.
string ErrorMessage(int error_number) {
  char buf[1024] = "";
  if (strerror_r(error_number, buf, sizeof buf) < 0) {
    snprintf(buf, sizeof buf, "strerror_r(%d): errno %d", error_number, errno);
  }

  return string(buf);
}

int64_t StatEpochNanoseconds(const portable_stat_struct& statbuf, StatTimes t) {
  switch (t) {
    case STAT_ATIME:
      return statbuf.st_atimespec.tv_sec * 1000000000L +
             statbuf.st_atimespec.tv_nsec;
    case STAT_CTIME:
      return statbuf.st_ctimespec.tv_sec * 1000000000L +
             statbuf.st_ctimespec.tv_nsec;
    case STAT_MTIME:
      return statbuf.st_mtimespec.tv_sec * 1000000000L +
             statbuf.st_mtimespec.tv_nsec;
  }
}

ssize_t portable_getxattr(const char *path, const char *name, void *value,
                          size_t size, bool *attr_not_found) {
  ssize_t result = getxattr(path, name, value, size, 0, 0);
  *attr_not_found = (errno == ENOATTR);
  return result;
}

ssize_t portable_lgetxattr(const char *path, const char *name, void *value,
                           size_t size, bool *attr_not_found) {
  ssize_t result = getxattr(path, name, value, size, 0, XATTR_NOFOLLOW);
  *attr_not_found = (errno == ENOATTR);
  return result;
}

}  // namespace blaze_jni
