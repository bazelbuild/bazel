// Copyright 2024 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.skyframe.serialization.autocodec;

/** Test-data for {@link BrokenTypeMirrorTest}. */
@SuppressWarnings({"UnusedVariable", "FieldCanBeLocal"})
class Parent {
  // These fields private, so they are elided in their corresponding header jar files.
  private final int parentField1;
  private final int parentField2;

  Parent(int parentField1, int parentField2) {
    this.parentField1 = parentField1;
    this.parentField2 = parentField2;
  }
}
