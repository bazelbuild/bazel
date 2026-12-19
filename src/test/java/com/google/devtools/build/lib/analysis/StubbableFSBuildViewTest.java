// Copyright 2022 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.analysis;

import static com.google.common.truth.Truth.assertThat;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.Iterables;
import com.google.devtools.build.lib.analysis.util.BuildViewTestBase;
import com.google.devtools.build.lib.server.FailureDetails.PackageLoading;
import com.google.devtools.build.lib.testutil.ManualClock;
import com.google.devtools.build.lib.util.DetailedExitCode;
import com.google.devtools.build.lib.util.ExitCode;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import java.io.IOException;
import java.io.InputStream;
import java.util.HashMap;
import java.util.Map;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** BuildViewTest where it's possible to stub the FileSystem operations. */
@RunWith(JUnit4.class)
public class StubbableFSBuildViewTest extends BuildViewTestBase {
  @Override
  protected FileSystem createFileSystem() {
    return new StubbableFs(new ManualClock());
  }

  private StubbableFs getStubbableFS() {
    return (StubbableFs) fileSystem;
  }

  // Regression test for b/227641207.
  @Test
  public void testCatastrophicAnalysisErrorAspect_keepGoing_noCrashCatastrophicErrorReported()
      throws Exception {
    // We're expecting failures.
    reporter.removeHandler(failFastHandler);
    Path pathToBuildB = scratch.file("b/BUILD", "cc_library(name='b')");
    scratch.file(
        "a/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name='a', srcs = ['a.cc'], deps = ['//b:b'])");
    scratch.file("a/a.cc", "");
    scratch.file(
        "a/aspect.bzl",
        """
        def _impl(target, ctx):
            print("This aspect does nothing")
            return []

        MyAspect = aspect(implementation = _impl)
        """);
    getStubbableFS().stubFastDigestError(pathToBuildB, new IOException("testException"));
    AnalysisFailureRecorder recorder = new AnalysisFailureRecorder();
    eventBus.register(recorder);

    AnalysisResult result =
        update(
            eventBus,
            defaultFlags().with(Flag.KEEP_GOING),
            ImmutableList.of("a/aspect.bzl%MyAspect"),
            "//a");

    assertThat(result.hasError()).isTrue();
    assertThat(DetailedExitCode.of(result.getFailureDetail()).getExitCode())
        .isEqualTo(ExitCode.LOCAL_ENVIRONMENTAL_ERROR);
    assertThat(result.getFailureDetail().getPackageLoading().getCode())
        .isEqualTo(PackageLoading.Code.PERSISTENT_INCONSISTENT_FILESYSTEM_ERROR);
    assertThat(result.getFailureDetail().getMessage())
        .contains(
            "Inconsistent filesystem operations. 'stat' said /workspace/b/BUILD is a file but then"
                + " we later encountered error 'testException' which indicates that"
                + " /workspace/b/BUILD is no longer a file.");
    assertThat(recorder.events).hasSize(1);
    assertThat(
            Iterables.getOnlyElement(recorder.events)
                .getRootCauses()
                .getSingleton()
                .getDetailedExitCode()
                .getFailureDetail()
                .getMessage())
        .contains(
            "Inconsistent filesystem operations. 'stat' said /workspace/b/BUILD is a file but then"
                + " we later encountered error 'testException' which indicates that"
                + " /workspace/b/BUILD is no longer a file.");
  }

  // Regression test for b/227641207.
  @Test
  public void testCatastrophicAnalysisError_keepGoing_noCrashCatastrophicErrorReported()
      throws Exception {
    // We're expecting failures.
    reporter.removeHandler(failFastHandler);
    Path pathToBuildB = scratch.file("b/BUILD", "cc_library(name='b')");
    scratch.file(
        "a/BUILD",
        "load('@rules_cc//cc:cc_library.bzl', 'cc_library')",
        "cc_library(name='a', srcs = ['a.cc'], deps = ['//b:b'])");
    scratch.file("a/a.cc", "");
    getStubbableFS().stubFastDigestError(pathToBuildB, new IOException("testExeception"));
    AnalysisFailureRecorder recorder = new AnalysisFailureRecorder();
    eventBus.register(recorder);

    AnalysisResult result = update(eventBus, defaultFlags().with(Flag.KEEP_GOING), "//a");

    assertThat(result.hasError()).isTrue();
    assertThat(DetailedExitCode.of(result.getFailureDetail()).getExitCode())
        .isEqualTo(ExitCode.LOCAL_ENVIRONMENTAL_ERROR);
    assertThat(result.getFailureDetail().getPackageLoading().getCode())
        .isEqualTo(PackageLoading.Code.PERSISTENT_INCONSISTENT_FILESYSTEM_ERROR);
    assertThat(result.getFailureDetail().getMessage())
        .contains(
            "Inconsistent filesystem operations. 'stat' said /workspace/b/BUILD is a file but then"
                + " we later encountered error 'testExeception' which indicates that"
                + " /workspace/b/BUILD is no longer a file.");
    assertThat(recorder.events).hasSize(1);
    assertThat(
            Iterables.getOnlyElement(recorder.events)
                .getRootCauses()
                .getSingleton()
                .getDetailedExitCode()
                .getFailureDetail()
                .getMessage())
        .contains(
            "Inconsistent filesystem operations. 'stat' said /workspace/b/BUILD is a file but then"
                + " we later encountered error 'testExeception' which indicates that"
                + " /workspace/b/BUILD is no longer a file.");
  }

  @Test
  public void depBuildFileIoException_keepGoing_preservesOtherIoExceptionOverUserError()
      throws Exception {
    reporter.removeHandler(failFastHandler);
    Path pathToBuildB = scratch.file("b/BUILD", "filegroup(name='b')");
    scratch.file("a/BUILD", "filegroup(name='a', srcs=['//b:b'])");
    scratch.file("c/BUILD", "filegroup(name='c', srcs=['//missing:missing'])");
    scratch.file("good/BUILD", "filegroup(name='good')");
    getStubbableFS().stubInputStreamError(pathToBuildB, new IOException("Input/output error"));

    AnalysisResult result =
        update(eventBus, defaultFlags().with(Flag.KEEP_GOING), "//c", "//a", "//good");

    assertThat(result.hasError()).isTrue();
    assertThat(result.getTargetsToBuild()).hasSize(1);
    assertThat(DetailedExitCode.of(result.getFailureDetail()).getExitCode())
        .isEqualTo(ExitCode.LOCAL_ENVIRONMENTAL_ERROR);
    assertThat(result.getFailureDetail().getPackageLoading().getCode())
        .isEqualTo(PackageLoading.Code.OTHER_IO_EXCEPTION);
    assertThat(result.getFailureDetail().getMessage()).contains("Input/output error");
  }

  @Test
  public void depStarlarkIoException_keepGoing_preservesOtherIoException() throws Exception {
    reporter.removeHandler(failFastHandler);
    Path pathToBzl = scratch.file("b/defs.bzl", "X = 1");
    scratch.file("b/BUILD", "load(':defs.bzl', 'X')", "filegroup(name='b')");
    scratch.file("a/BUILD", "filegroup(name='a', srcs=['//b:b'])");
    getStubbableFS().stubInputStreamError(pathToBzl, new IOException("Input/output error"));

    AnalysisResult result = update(eventBus, defaultFlags().with(Flag.KEEP_GOING), "//a");

    assertThat(result.hasError()).isTrue();
    assertThat(DetailedExitCode.of(result.getFailureDetail()).getExitCode())
        .isEqualTo(ExitCode.LOCAL_ENVIRONMENTAL_ERROR);
    assertThat(result.getFailureDetail().getPackageLoading().getCode())
        .isEqualTo(PackageLoading.Code.OTHER_IO_EXCEPTION);
    assertThat(result.getFailureDetail().getMessage()).contains("Input/output error");
  }

  private static class StubbableFs extends InMemoryFileSystem {

    private final Map<PathFragment, IOException> stubbedFastDigestErrors = new HashMap<>();
    private final Map<PathFragment, IOException> stubbedInputStreamErrors = new HashMap<>();
    private final Map<PathFragment, byte[]> stubbedInputStreamDigests = new HashMap<>();

    StubbableFs(ManualClock manualClock) {
      super(manualClock, DigestHashFunction.SHA256);
    }

    void stubFastDigestError(Path path, IOException error) {
      stubbedFastDigestErrors.put(path.asFragment(), error);
    }

    void stubInputStreamError(Path path, IOException error) throws IOException {
      PathFragment fragment = path.asFragment();
      stubbedInputStreamDigests.put(fragment, getDigest(fragment));
      stubbedInputStreamErrors.put(fragment, error);
    }

    @Override
    @SuppressWarnings("UnsynchronizedOverridesSynchronized")
    public byte[] getFastDigest(PathFragment path) throws IOException {
      if (stubbedFastDigestErrors.containsKey(path)) {
        throw stubbedFastDigestErrors.get(path);
      }
      if (stubbedInputStreamDigests.containsKey(path)) {
        return stubbedInputStreamDigests.get(path);
      }
      return getDigest(path);
    }

    @Override
    public synchronized InputStream getInputStream(PathFragment path) throws IOException {
      if (stubbedInputStreamErrors.containsKey(path)) {
        throw stubbedInputStreamErrors.get(path);
      }
      return super.getInputStream(path);
    }
  }
}
