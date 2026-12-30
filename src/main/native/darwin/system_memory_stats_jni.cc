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
#include <mach/mach_host.h>
#include <mach/mach_init.h>
#include <mach/mach_port.h>
#include <mach/vm_statistics.h>

#include <cstdint>

namespace blaze_jni {

extern "C" JNIEXPORT jlong JNICALL
Java_com_google_devtools_build_lib_actions_MachineLoadProvider_getDarwinMemoryUsageBytesNative(
    JNIEnv* env, jclass clazz) {
  mach_port_t host = mach_host_self();
  vm_size_t page_size = 0;
  kern_return_t kr = host_page_size(host, &page_size);
  if (kr != KERN_SUCCESS || page_size == 0) {
    mach_port_deallocate(mach_task_self(), host);
    return -1;
  }

  vm_statistics64_data_t vm_stats;
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  kr = host_statistics64(host, HOST_VM_INFO64,
                         reinterpret_cast<host_info64_t>(&vm_stats), &count);
  mach_port_deallocate(mach_task_self(), host);
  if (kr != KERN_SUCCESS) {
    return -1;
  }

  // Match Activity Monitor's "Memory Used" (App + Wired + Compressed),
  // excluding reclaimable file-backed cache, purgeable, free, and speculative
  // pages.
  uint64_t app_pages =
      vm_stats.internal_page_count > vm_stats.purgeable_count
          ? vm_stats.internal_page_count - vm_stats.purgeable_count
          : 0;
  uint64_t used_pages =
      app_pages + vm_stats.wire_count + vm_stats.compressor_page_count;
  return static_cast<jlong>(used_pages * static_cast<uint64_t>(page_size));
}

}  // namespace blaze_jni
