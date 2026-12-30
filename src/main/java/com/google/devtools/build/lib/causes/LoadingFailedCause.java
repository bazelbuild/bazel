// Copyright 2018 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.causes;

import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.util.DetailedExitCode;

/**
 * Failure due to something associated with a label during loading, used to distinguish loading
 * failures from other analysis failures.
 */
public class LoadingFailedCause extends LabelCause {
  public LoadingFailedCause(Label label, DetailedExitCode detailedExitCode) {
    // Dependent targets are reported with this exit code, but the failure is about this label.
    super(label, detailedExitCode.withSubjectIfAbsent(label.toString()));
  }
}
