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

#include <jni.h>
#include <mach/mach.h>
#include <mach/vm_page_size.h>

#include <cstdint>

#include "src/main/cpp/util/logging.h"

namespace blaze_jni {

// Returns the bytes of physical memory in use, counted the way Activity
// Monitor counts "Memory Used": app memory (anonymous pages that aren't
// purgeable), wired pages and pages held by the compressor. The rest of
// memory is free, file-backed or purgeable, and macOS reclaims it on demand.
// Returns -1 if the kernel doesn't answer.
extern "C" JNIEXPORT jlong JNICALL
Java_com_google_devtools_build_lib_actions_MachineLoadProvider_usedMemoryBytesNative(
    JNIEnv*, jclass) {
  static const mach_port_t host = mach_host_self();
  vm_statistics64_data_t stats;
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  kern_return_t status = host_statistics64(
      host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&stats), &count);
  if (status != KERN_SUCCESS) {
    BAZEL_LOG(ERROR) << "host_statistics64 failed: " << status;
    return -1;
  }
  uint64_t app_pages = stats.internal_page_count > stats.purgeable_count
                           ? stats.internal_page_count - stats.purgeable_count
                           : 0;
  uint64_t used_pages =
      app_pages + stats.wire_count + stats.compressor_page_count;
  return static_cast<jlong>(used_pages * vm_kernel_page_size);
}

}  // namespace blaze_jni
