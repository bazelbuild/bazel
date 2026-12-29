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

package com.google.devtools.build.lib.cmdline;

import static com.google.common.truth.Truth.assertThat;

import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link RepositoryNameValidator}. */
@RunWith(JUnit4.class)
public final class RepositoryNameValidatorTest {

  @Test
  public void validateRepositoryName() {
    assertThat(RepositoryNameValidator.validateRepositoryName("")).isNull();
    assertThat(RepositoryNameValidator.validateRepositoryName("_builtins")).isNull();
    assertThat(RepositoryNameValidator.validateRepositoryName("foo")).isNull();
    assertThat(RepositoryNameValidator.validateRepositoryName("foo_bar")).isNull();
    assertThat(RepositoryNameValidator.validateRepositoryName("foo-bar")).isNull();
    assertThat(RepositoryNameValidator.validateRepositoryName("foo.bar")).isNull();
    assertThat(RepositoryNameValidator.validateRepositoryName("..foo")).isNull();
    assertThat(RepositoryNameValidator.validateRepositoryName("foo..")).isNull();
    assertThat(RepositoryNameValidator.validateRepositoryName(".foo")).isNull();
    assertThat(RepositoryNameValidator.validateRepositoryName("foo+bar")).isNull();

    assertThat(RepositoryNameValidator.validateRepositoryName("."))
        .isEqualTo("repo names are not allowed to be '.'");
    assertThat(RepositoryNameValidator.validateRepositoryName(".."))
        .isEqualTo("repo names are not allowed to be '..'");
    assertThat(RepositoryNameValidator.validateRepositoryName("foo/bar"))
        .isEqualTo("repo names may contain only A-Z, a-z, 0-9, '-', '_', '.' and '+'");
    assertThat(RepositoryNameValidator.validateRepositoryName("foo@"))
        .isEqualTo("repo names may contain only A-Z, a-z, 0-9, '-', '_', '.' and '+'");
    assertThat(RepositoryNameValidator.validateRepositoryName("foo\0"))
        .isEqualTo("repo names may contain only A-Z, a-z, 0-9, '-', '_', '.' and '+'");
  }

  @Test
  public void validateUserProvidedRepoName() {
    assertThat(RepositoryNameValidator.validateUserProvidedRepoName("foo")).isNull();
    assertThat(RepositoryNameValidator.validateUserProvidedRepoName("1foo")).isNull();
    assertThat(RepositoryNameValidator.validateUserProvidedRepoName("foo_bar")).isNull();
    assertThat(RepositoryNameValidator.validateUserProvidedRepoName("foo-bar")).isNull();
    assertThat(RepositoryNameValidator.validateUserProvidedRepoName("foo.bar")).isNull();
    assertThat(RepositoryNameValidator.validateUserProvidedRepoName("foo..")).isNull();
    assertThat(RepositoryNameValidator.validateUserProvidedRepoName("foo.33")).isNull();

    String expectedError =
        "valid names may contain only A-Z, a-z, 0-9, '-', '_', '.', and must start with a letter or"
            + " a number";
    assertThat(RepositoryNameValidator.validateUserProvidedRepoName("")).isEqualTo(expectedError);
    assertThat(RepositoryNameValidator.validateUserProvidedRepoName(".foo"))
        .isEqualTo(expectedError);
    assertThat(RepositoryNameValidator.validateUserProvidedRepoName("_foo"))
        .isEqualTo(expectedError);
    assertThat(RepositoryNameValidator.validateUserProvidedRepoName("-foo"))
        .isEqualTo(expectedError);
    assertThat(RepositoryNameValidator.validateUserProvidedRepoName("foo+bar"))
        .isEqualTo(expectedError);
    assertThat(RepositoryNameValidator.validateUserProvidedRepoName("foo/bar"))
        .isEqualTo(expectedError);
    assertThat(RepositoryNameValidator.validateUserProvidedRepoName("@foo"))
        .isEqualTo(expectedError);
  }

  @Test
  public void validateModuleName() {
    assertThat(RepositoryNameValidator.validateModuleName("a")).isNull();
    assertThat(RepositoryNameValidator.validateModuleName("abc")).isNull();
    assertThat(RepositoryNameValidator.validateModuleName("a3")).isNull();
    assertThat(RepositoryNameValidator.validateModuleName("a.e")).isNull();
    assertThat(RepositoryNameValidator.validateModuleName("a.-_e")).isNull();

    String expectedError =
        "valid names must 1) only contain lowercase letters (a-z), digits (0-9), dots (.), hyphens"
            + " (-), and underscores (_); 2) begin with a lowercase letter; 3) end with a lowercase"
            + " letter or digit.";
    assertThat(RepositoryNameValidator.validateModuleName("")).isEqualTo(expectedError);
    assertThat(RepositoryNameValidator.validateModuleName("1foo")).isEqualTo(expectedError);
    assertThat(RepositoryNameValidator.validateModuleName("fooBar")).isEqualTo(expectedError);
    assertThat(RepositoryNameValidator.validateModuleName("_foo")).isEqualTo(expectedError);
    assertThat(RepositoryNameValidator.validateModuleName("foo_")).isEqualTo(expectedError);
    assertThat(RepositoryNameValidator.validateModuleName("foo-")).isEqualTo(expectedError);
    assertThat(RepositoryNameValidator.validateModuleName("foo.")).isEqualTo(expectedError);
    assertThat(RepositoryNameValidator.validateModuleName("foo#bar")).isEqualTo(expectedError);
    assertThat(RepositoryNameValidator.validateModuleName("foo~bar")).isEqualTo(expectedError);
    assertThat(RepositoryNameValidator.validateModuleName("foo+bar")).isEqualTo(expectedError);
  }
}
