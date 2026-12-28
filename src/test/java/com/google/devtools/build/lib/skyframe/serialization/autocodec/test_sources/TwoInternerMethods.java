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

import com.google.devtools.build.lib.skyframe.serialization.autocodec.AutoCodec;

/** Error case where two methods are tagged with Interner. */
@AutoCodec
final class TwoInternerMethods {
  private final long value;

  TwoInternerMethods(long value) {
    this.value = value;
  }

  @AutoCodec.Interner
  static TwoInternerMethods intern1(TwoInternerMethods value) {
    return value;
  }

  @AutoCodec.Interner
  static TwoInternerMethods intern2(TwoInternerMethods value) {
    return value;
  }
}
