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
package com.google.devtools.build.lib.remote.common;

import java.io.IOException;

/**
 * Indicates that a cache answered a download with data that can't be the requested blob.
 *
 * <p>Unlike other {@link IOException}s of a download, it never stems from writing the blob to disk.
 */
public class CorruptDownloadException extends IOException {
  protected CorruptDownloadException() {}

  public CorruptDownloadException(String message) {
    super(message);
  }

  public CorruptDownloadException(String message, Throwable cause) {
    super(message, cause);
  }
}
