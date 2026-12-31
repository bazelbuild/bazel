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

package com.google.devtools.build.lib.bazel.repository.cache;

/**
 * How many bytes the checks of one command deleted that the file system may still report as used,
 * as APFS, btrfs and ZFS do for a while. Otherwise each check would delete that much again.
 */
final class UnreportedFreeSpace {
  private long bytes;

  long bytes() {
    return bytes;
  }

  /**
   * Returns how many bytes a check has to delete.
   *
   * @param usable the free space that the file system reports now
   */
  long missing(long minFreeSpace, long usable) {
    long missing = Math.max(0, minFreeSpace - usable);
    bytes = Math.min(bytes, missing);
    return missing - bytes;
  }

  /**
   * Updates this after a check deleted entries.
   *
   * @param usableAtStart the free space before the check deleted entries
   * @param usable the free space that the file system reports now
   * @param deleted the size of the entries that the check deleted, plus {@link #bytes} at its start
   */
  void update(long minFreeSpace, long usableAtStart, long usable, long deleted) {
    long unreported = Math.max(0, minFreeSpace - usable);
    bytes = usable > usableAtStart ? 0 : Math.min(unreported, deleted);
  }
}
