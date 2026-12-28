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

import com.google.devtools.build.lib.skyframe.serialization.VisibleForSerialization;
import com.google.devtools.build.lib.skyframe.serialization.autocodec.AutoCodec;
import java.util.List;
import java.util.stream.Collectors;

/** Checks that @AutoCodec processor will fail in case of a parameter type mismatch. */
@AutoCodec
class WrongParameterType {
  private final List<String> values;

  @VisibleForSerialization
  WrongParameterType(List<Integer> values) {
    this.values =
        values.stream().map(integer -> Integer.toString(integer)).collect(Collectors.toList());
  }
}
