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
package com.google.devtools.common.options;

import static com.google.common.truth.Truth.assertThat;
import static org.junit.Assert.assertThrows;

import com.github.benmanes.caffeine.cache.CaffeineSpec;
import com.google.devtools.common.options.Converters.CaffeineSpecConverter;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import org.junit.Test;
import org.junit.runner.RunWith;

/** Tests for {@link CaffeineSpecConverter}. */
@RunWith(TestParameterInjector.class)
public final class CaffeineSpecConverterTest {

  private final CaffeineSpecConverter converter = new CaffeineSpecConverter();

  @Test
  public void convert_validSpec_returnsParsedSpec(
      @TestParameter({
            "",
            "maximumSize=0",
            "maximumSize=100,expireAfterWrite=10m,recordStats",
            "initialCapacity=16,maximumSize=100,expireAfterAccess=5m,weakKeys,weakValues",
            "softValues,expireAfterWrite=0s",
            "initialCapacity=2147483647",
            "maximumSize=9223372036854775807",
            "initialCapacity=2147483647,maximumSize=9223372036854775807",
            "initialCapacity = 2147483647, maximumSize = 9223372036854775807",
          })
          String spec)
      throws OptionsParsingException {
    assertThat(converter.convert(spec)).isEqualTo(CaffeineSpec.parse(spec));
  }

  @Test
  public void convert_invalidSyntaxOrValue_throwsOptionsParsingException(
      @TestParameter({
            "unknownKey=1",
            "maximumSize=abc",
            "maximumSize=1,maximumWeight=1",
            "weakValues,softValues",
            "expireAfterWrite=-1s",
            // Use -2 instead of -1: Caffeine 3.1.8 uses -1 as its unset sentinel in CaffeineSpec.
            "initialCapacity=-2",
            "initialCapacity=-2,maximumSize=10",
            "maximumSize=-2",
            "maximumWeight=-2",
            "refreshAfterWrite=0s",
          })
          String spec) {
    OptionsParsingException thrown =
        assertThrows(OptionsParsingException.class, () -> converter.convert(spec));
    assertThat(thrown).hasMessageThat().startsWith("Failed to parse CaffeineSpec: ");
    assertThat(thrown).hasCauseThat().isInstanceOf(IllegalArgumentException.class);
  }

  @Test
  public void convert_maximumWeightWithoutWeigher_throwsOptionsParsingException(
      @TestParameter({
            "maximumWeight=0",
            "maximumWeight=1",
            "initialCapacity=2147483647,maximumWeight=1",
          })
          String spec) {
    OptionsParsingException thrown =
        assertThrows(OptionsParsingException.class, () -> converter.convert(spec));
    assertThat(thrown)
        .hasMessageThat()
        .isEqualTo("Failed to parse CaffeineSpec: maximumWeight requires weigher");
    assertThat(thrown).hasCauseThat().isInstanceOf(IllegalStateException.class);
  }

  @Test
  public void convert_refreshAfterWriteWithoutLoader_throwsOptionsParsingException() {
    OptionsParsingException thrown =
        assertThrows(
            OptionsParsingException.class, () -> converter.convert("refreshAfterWrite=1m"));
    assertThat(thrown)
        .hasMessageThat()
        .isEqualTo("Failed to parse CaffeineSpec: refreshAfterWrite requires a LoadingCache");
    assertThat(thrown).hasCauseThat().isInstanceOf(IllegalStateException.class);
  }
}
