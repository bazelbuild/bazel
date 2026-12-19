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

package com.google.devtools.build.lib.runtime.commands;

import static com.google.common.truth.Truth.assertThat;

import com.google.common.collect.ImmutableList;
import com.google.devtools.build.lib.buildtool.util.BuildIntegrationTestCase;
import com.google.devtools.build.lib.runtime.BlazeCommandDispatcher;
import com.google.devtools.build.lib.runtime.BlazeCommandResult;
import com.google.devtools.build.lib.server.FailureDetails.ConfigurableQuery.Code;
import com.google.devtools.build.lib.server.FailureDetails.Query;
import com.google.devtools.build.lib.util.io.RecordingOutErr;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.PathTransformingDelegateFileSystem;
import java.io.IOException;
import java.io.OutputStream;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link CqueryCommand}. */
@RunWith(JUnit4.class)
public final class CqueryCommandTest extends BuildIntegrationTestCase {
  private static final String FAILING_OUTPUT_FILE = "failing_output";

  private BlazeCommandDispatcher dispatcher;

  @Override
  protected FileSystem createFileSystem() throws Exception {
    return new PathTransformingDelegateFileSystem(super.createFileSystem()) {
      @Override
      public OutputStream getOutputStream(PathFragment path, boolean append, boolean internal)
          throws IOException {
        if (path.getBaseName().equals(FAILING_OUTPUT_FILE)) {
          return new OutputStream() {
            @Override
            public void write(int b) throws IOException {
              throw new IOException("disk full");
            }

            @Override
            public void flush() throws IOException {
              throw new IOException("disk full");
            }
          };
        }
        return super.getOutputStream(path, append, internal);
      }
    };
  }

  @Before
  public void setUpDispatcher() throws Exception {
    getRuntime().getCommandMap().put("cquery", new CqueryCommand());
    dispatcher = new BlazeCommandDispatcher(getRuntime());
    write(
        "foo/BUILD",
        """
        load("//test_defs:foo_library.bzl", "foo_library")

        foo_library(name = "a")
        """);
  }

  @Test
  public void wideLabelQuery_preservesSplitConfigurationsAndSources() throws Exception {
    assertWideLabelQueryRows();
  }

  @Test
  public void wideLabelQueryWithExplicitUniverse_preservesSplitConfigurationsAndSources()
      throws Exception {
    assertWideLabelQueryRows("--universe_scope=//wide:*");
  }

  private void assertWideLabelQueryRows(String... extraOptions) throws Exception {
    write(
        "wide/defs.bzl",
        """
        def _impl(ctx):
            return []

        flavor = rule(implementation = _impl, build_setting = config.string(flag = True))

        def _split(settings, attr):
            return [{"//wide:flavor": str(i)} for i in range(128)]

        fanout = rule(implementation = _impl, attrs = {
            "dep": attr.label(cfg = transition(
                implementation = _split,
                inputs = [],
                outputs = ["//wide:flavor"],
            )),
        })
        """);
    write("wide/data", "hello");
    // Enough labels and configurations to exercise the whole-graph index.
    write(
        "wide/BUILD",
        """
        load(":defs.bzl", "fanout", "flavor")
        flavor(name = "flavor", build_setting_default = "")
        [filegroup(name = str(i)) for i in range(512)]
        filegroup(name = "leaf", srcs = ["data"])
        alias(name = "alias", actual = ":leaf")
        fanout(name = "root", dep = ":alias")
        """);
    var out = new RecordingOutErr();
    var result =
        dispatcher.exec(
            ImmutableList.<String>builder()
                .add("cquery")
                .addAll(runtimeWrapper.getOptions())
                .add(extraOptions)
                .add("//wide:*")
                .build(),
            "test",
            out);
    assertThat(result.isSuccess()).isTrue();
    var rows = out.outAsLatin1().lines().toList();
    assertThat(rows).contains("//wide:data (null)");
    for (String label : ImmutableList.of("//wide:leaf", "//wide:alias")) {
      var instances = rows.stream().filter(row -> row.startsWith(label + " (")).toList();
      assertThat(instances).hasSize(129); // Top-level configuration plus each split.
      assertThat(instances).containsNoDuplicates();
    }
  }

  @Test
  public void maxQueryExpressionDepthExceededFails() throws Exception {
    RecordingOutErr outErr = new RecordingOutErr();
    BlazeCommandResult result =
        dispatcher.exec(
            ImmutableList.<String>builder()
                .add("cquery")
                .addAll(runtimeWrapper.getOptions())
                .add("--max_query_expression_depth=1", "deps(deps(//foo:a))")
                .build(),
            "test",
            outErr);

    assertThat(result.isSuccess()).isFalse();
    assertThat(result.getDetailedExitCode().getFailureDetail().getConfigurableQuery().getCode())
        .isEqualTo(Code.EXPRESSION_PARSE_FAILURE);
    assertThat(result.getDetailedExitCode().getFailureDetail().getMessage())
        .contains("query exceeds maximum nesting depth of 1");
  }

  @Test
  public void maxQueryExpressionDepthWithinLimitSucceeds() throws Exception {
    RecordingOutErr outErr = new RecordingOutErr();
    BlazeCommandResult result =
        dispatcher.exec(
            ImmutableList.<String>builder()
                .add("cquery")
                .addAll(runtimeWrapper.getOptions())
                .add("--max_query_expression_depth=2", "deps(deps(//foo:a))")
                .build(),
            "test",
            outErr);

    assertThat(result.isSuccess()).isTrue();
    assertThat(outErr.outAsLatin1()).contains("//foo:a");
  }

  @Test
  public void outputWriteFailureFailsAcrossFormatsAndKeepGoing() throws Exception {
    write(
        "bar/BUILD",
        """
        genrule(
            name = "b",
            outs = ["b.txt"],
            cmd = "echo b > $@",
        )

        genrule(
            name = "a",
            srcs = [":b"],
            outs = ["a.txt"],
            cmd = "cat $< > $@",
        )
        """);

    ImmutableList<ImmutableList<String>> formatFlagSets =
        ImmutableList.of(
            ImmutableList.of("--output=label"),
            ImmutableList.of("--output=label_kind"),
            ImmutableList.of("--output=transitions", "--transitions=lite"),
            ImmutableList.of("--output=proto"),
            ImmutableList.of("--output=streamed_proto"),
            ImmutableList.of("--output=textproto"),
            ImmutableList.of("--output=jsonproto"),
            ImmutableList.of("--output=build"),
            ImmutableList.of("--output=graph"),
            ImmutableList.of("--output=starlark"),
            ImmutableList.of("--output=files"));

    ImmutableList<String> baseOptions = runtimeWrapper.getOptions();
    for (ImmutableList<String> formatFlags : formatFlagSets) {
      assertOutputWriteFails(
          baseOptions,
          ImmutableList.<String>builder().addAll(formatFlags).add("--keep_going").build());
    }
    assertOutputWriteFails(baseOptions, ImmutableList.of("--output=label", "--nokeep_going"));
  }

  private void assertOutputWriteFails(
      ImmutableList<String> baseOptions, ImmutableList<String> extraFlags) throws Exception {
    BlazeCommandResult result =
        dispatcher.exec(
            ImmutableList.<String>builder()
                .add("cquery")
                .addAll(baseOptions)
                .addAll(extraFlags)
                .add("--output_file=" + FAILING_OUTPUT_FILE, "deps(//bar:a)")
                .build(),
            "test",
            new RecordingOutErr());

    assertThat(result.isSuccess()).isFalse();
    assertThat(result.getExitCode().getNumericExitCode()).isEqualTo(36);
    assertThat(result.getDetailedExitCode().getFailureDetail().getQuery().getCode())
        .isEqualTo(Query.Code.OUTPUT_FORMATTER_IO_EXCEPTION);
    assertThat(result.getDetailedExitCode().getFailureDetail().getMessage()).contains("disk full");
  }
}
