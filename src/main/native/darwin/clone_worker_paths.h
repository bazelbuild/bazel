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

#ifndef BAZEL_SRC_MAIN_NATIVE_DARWIN_CLONE_WORKER_PATHS_H_
#define BAZEL_SRC_MAIN_NATIVE_DARWIN_CLONE_WORKER_PATHS_H_

#include <string>

namespace blaze_jni {

int OpenSandboxParent(const char* root, const char* relative,
                      std::string* basename, bool create_missing = false,
                      bool* missing_parent = nullptr);
int DeleteSandboxEntry(int parent_fd, const char* name);

}  // namespace blaze_jni

#endif  // BAZEL_SRC_MAIN_NATIVE_DARWIN_CLONE_WORKER_PATHS_H_
