// Copyright 2020 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.util;

import static com.google.common.truth.Truth.assertThat;
import static com.google.devtools.build.lib.util.subjects.DetailedExitCodeSubjectFactory.assertThatDetailedExitCode;

import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.server.FailureDetails.Interrupted;
import com.google.devtools.build.lib.server.FailureDetails.SourceLocation;
import net.starlark.java.syntax.Location;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link DetailedExitCode}. */
@RunWith(JUnit4.class)
public class DetailedExitCodeTest {

  @Test
  public void testGetInterruptedExitCode() {
    assertThatDetailedExitCode(
            DetailedExitCode.of(
                FailureDetail.newBuilder()
                    .setMessage("interrupted")
                    .setInterrupted(
                        Interrupted.newBuilder().setCode(Interrupted.Code.INTERRUPTED_UNKNOWN))
                    .build()))
        .hasExitCode(ExitCode.INTERRUPTED);
  }

  @Test
  public void withSubjectAndLocationIfAbsent_keepsFirstValueAndExitCode() {
    FailureDetail failureDetail =
        FailureDetail.newBuilder()
            .setMessage("interrupted")
            .setInterrupted(
                Interrupted.newBuilder().setCode(Interrupted.Code.INTERRUPTED_UNKNOWN))
            .build();
    Location location = Location.fromFileLineColumn("a/BUILD", 3, 5);
    SourceLocation sourceLocation =
        SourceLocation.newBuilder().setFile("a/BUILD").setLine(3).setColumn(5).build();

    // An exit code other than the one registered for the failure detail.
    DetailedExitCode detailedExitCode =
        DetailedExitCode.of(ExitCode.BUILD_FAILURE, failureDetail)
            .withSubjectIfAbsent("//a:a")
            .withLocationIfAbsent(location)
            .withSubjectIfAbsent("//b:b")
            .withLocationIfAbsent(Location.fromFile("b/BUILD"));

    assertThat(detailedExitCode)
        .isEqualTo(
            DetailedExitCode.of(
                ExitCode.BUILD_FAILURE,
                failureDetail.toBuilder().setSubject("//a:a").setLocation(sourceLocation).build()));
    assertThat(
            DetailedExitCode.success()
                .withSubjectIfAbsent("//a:a")
                .withLocationIfAbsent(location))
        .isEqualTo(DetailedExitCode.success());
  }
}
