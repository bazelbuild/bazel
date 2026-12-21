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
package com.google.devtools.build.lib.skyframe;

import static com.google.common.truth.Truth.assertThat;

import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.server.FailureDetails.PackageLoading;
import com.google.devtools.build.lib.util.DetailedExitCode;
import javax.annotation.Nullable;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Unit tests for {@link DetailedException}. */
@RunWith(JUnit4.class)
public final class DetailedExceptionTest {

  private static final DetailedExitCode INFRA_CODE =
      DetailedExitCode.of(
          FailureDetail.newBuilder()
              .setMessage("io error")
              .setPackageLoading(
                  PackageLoading.newBuilder().setCode(PackageLoading.Code.OTHER_IO_EXCEPTION))
              .build());

  private static final DetailedExitCode OUTER_INFRA_CODE =
      DetailedExitCode.of(
          FailureDetail.newBuilder()
              .setMessage("outer io error")
              .setPackageLoading(
                  PackageLoading.newBuilder().setCode(PackageLoading.Code.OTHER_IO_EXCEPTION))
              .build());

  private static final DetailedExitCode USER_CODE =
      DetailedExitCode.of(
          FailureDetail.newBuilder()
              .setMessage("missing package")
              .setPackageLoading(
                  PackageLoading.newBuilder().setCode(PackageLoading.Code.PACKAGE_MISSING))
              .build());

  @Test
  public void findInfrastructureDetailedExitCode_null_returnsNull() {
    assertThat(DetailedException.findInfrastructureDetailedExitCode(null)).isNull();
  }

  @Test
  public void findInfrastructureDetailedExitCode_noDetailedException_returnsNull() {
    Exception error = new Exception("outer", new Exception("inner"));
    assertThat(DetailedException.findInfrastructureDetailedExitCode(error)).isNull();
  }

  @Test
  public void findInfrastructureDetailedExitCode_directInfra_returnsExitCode() {
    Exception error = new TestDetailedException(INFRA_CODE, /* cause= */ null);
    assertThat(DetailedException.findInfrastructureDetailedExitCode(error)).isEqualTo(INFRA_CODE);
  }

  @Test
  public void findInfrastructureDetailedExitCode_directNonInfra_returnsNull() {
    Exception error = new TestDetailedException(USER_CODE, /* cause= */ null);
    assertThat(DetailedException.findInfrastructureDetailedExitCode(error)).isNull();
  }

  @Test
  public void findInfrastructureDetailedExitCode_wrappedInfra_returnsExitCode() {
    Exception error =
        new Exception("outer", new Exception("mid", new TestDetailedException(INFRA_CODE, null)));
    assertThat(DetailedException.findInfrastructureDetailedExitCode(error)).isEqualTo(INFRA_CODE);
  }

  @Test
  public void findInfrastructureDetailedExitCode_nonInfraWrappingInfra_returnsNull() {
    Exception error =
        new TestDetailedException(USER_CODE, new TestDetailedException(INFRA_CODE, null));
    assertThat(DetailedException.findInfrastructureDetailedExitCode(error)).isNull();
  }

  @Test
  public void findInfrastructureDetailedExitCode_nullCodeWrappingInfra_returnsNull() {
    Exception error = new TestDetailedException(null, new TestDetailedException(INFRA_CODE, null));
    assertThat(DetailedException.findInfrastructureDetailedExitCode(error)).isNull();
  }

  @Test
  public void findInfrastructureDetailedExitCode_infraWrappingInfra_returnsFirst() {
    Exception error =
        new TestDetailedException(OUTER_INFRA_CODE, new TestDetailedException(INFRA_CODE, null));
    assertThat(DetailedException.findInfrastructureDetailedExitCode(error))
        .isEqualTo(OUTER_INFRA_CODE);
  }

  private static final class TestDetailedException extends Exception implements DetailedException {
    @Nullable private final DetailedExitCode exitCode;

    TestDetailedException(@Nullable DetailedExitCode exitCode, @Nullable Throwable cause) {
      super(cause);
      this.exitCode = exitCode;
    }

    @Override
    @Nullable
    public DetailedExitCode getDetailedExitCode() {
      return exitCode;
    }
  }
}
