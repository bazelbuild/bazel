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
package com.google.devtools.build.lib.buildtool;

import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.Truth.assertWithMessage;
import static java.nio.charset.StandardCharsets.UTF_8;
import static java.util.concurrent.TimeUnit.SECONDS;
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.util.concurrent.Futures;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.devtools.build.lib.actions.BuildFailedException;
import com.google.devtools.build.lib.analysis.AnalysisProtosV2.Action;
import com.google.devtools.build.lib.analysis.AnalysisProtosV2.ActionGraphContainer;
import com.google.devtools.build.lib.buildeventstream.ArtifactGroupNamer;
import com.google.devtools.build.lib.buildeventstream.BuildEvent.LocalFile;
import com.google.devtools.build.lib.buildeventstream.BuildEvent.LocalFile.LocalFileCompression;
import com.google.devtools.build.lib.buildeventstream.BuildEvent.LocalFile.LocalFileType;
import com.google.devtools.build.lib.buildeventstream.BuildEventArtifactUploader;
import com.google.devtools.build.lib.buildeventstream.BuildEventContext;
import com.google.devtools.build.lib.buildeventstream.BuildEventProtocolOptions;
import com.google.devtools.build.lib.buildeventstream.BuildEventStreamProtos;
import com.google.devtools.build.lib.buildeventstream.BuildToolLogs;
import com.google.devtools.build.lib.buildeventstream.BuildToolLogs.LogFileEntry;
import com.google.devtools.build.lib.buildeventstream.PathConverter;
import com.google.devtools.build.lib.buildtool.AqueryProcessor.AqueryActionFilterException;
import com.google.devtools.build.lib.buildtool.util.BuildIntegrationTestCase;
import com.google.devtools.build.lib.cmdline.TargetPattern;
import com.google.devtools.build.lib.events.EventKind;
import com.google.devtools.build.lib.query2.aquery.ActionGraphQueryEnvironment;
import com.google.devtools.build.lib.query2.aquery.AqueryOptions;
import com.google.devtools.build.lib.query2.engine.QueryEnvironment.QueryFunction;
import com.google.devtools.build.lib.query2.engine.QueryExpression;
import com.google.devtools.build.lib.query2.engine.QueryExpressionResolver;
import com.google.devtools.build.lib.query2.engine.QueryParser;
import com.google.devtools.build.lib.query2.engine.QueryParser.ParserOptions;
import com.google.devtools.build.lib.runtime.BlazeCommandDispatcher;
import com.google.devtools.build.lib.runtime.BlazeCommandResult;
import com.google.devtools.build.lib.runtime.BlazeModule;
import com.google.devtools.build.lib.runtime.BlazeRuntime;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.runtime.ServerBuilder;
import com.google.devtools.build.lib.runtime.commands.AqueryCommand;
import com.google.devtools.build.lib.server.FailureDetails.ActionQuery.Code;
import com.google.devtools.build.lib.server.FailureDetails.Query;
import com.google.devtools.build.lib.skyframe.actiongraph.v2.AqueryOutputHandler.OutputType;
import com.google.devtools.build.lib.skyframe.actiongraph.v2.StreamedConsumingOutputHandler;
import com.google.devtools.build.lib.util.io.RecordingOutErr;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.PathTransformingDelegateFileSystem;
import com.google.devtools.common.options.OptionsBase;
import com.google.devtools.common.options.OptionsParsingResult;
import com.google.protobuf.CodedOutputStream;
import com.google.protobuf.ExtensionRegistry;
import io.netty.util.AbstractReferenceCounted;
import io.netty.util.ReferenceCounted;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.function.Supplier;
import javax.annotation.Nullable;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Integration tests for aquery. */
@RunWith(JUnit4.class)
public class AqueryBuildToolTest extends BuildIntegrationTestCase {
  private static final String FAILING_OUTPUT_FILE = "failing_output";

  private final ByteArrayOutputStream streamedDumpOutput = new ByteArrayOutputStream();
  private ImmutableMap<String, QueryFunction> functions;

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

  @Override
  protected BlazeRuntime.Builder getRuntimeBuilder() throws Exception {
    return super.getRuntimeBuilder()
        .addBlazeModule(
            new BlazeModule() {
              @Override
              public void serverInit(OptionsParsingResult startupOptions, ServerBuilder builder) {
                builder.addBuildEventArtifactUploaderFactory(
                    (CommandEnvironment env) -> new TestStreamingArtifactUploader(),
                    "test_streaming");
              }

              @Override
              public ImmutableList<Class<? extends OptionsBase>> getCommonCommandOptions() {
                return ImmutableList.of(BuildEventProtocolOptions.class);
              }
            });
  }

  private final class TestStreamingArtifactUploader extends AbstractReferenceCounted
      implements BuildEventArtifactUploader {
    @Override
    public ListenableFuture<PathConverter> upload(Map<Path, LocalFile> files) {
      return Futures.immediateFuture(PathConverter.NO_CONVERSION);
    }

    @Override
    public UploadContext startUpload(
        LocalFileType type, @Nullable Supplier<InputStream> inputSupplier) {
      return new UploadContext() {
        @Override
        public OutputStream getOutputStream() {
          return streamedDumpOutput;
        }

        @Override
        public ListenableFuture<String> uriFuture() {
          return Futures.immediateFuture("mem://aquery_dump.proto");
        }
      };
    }

    @Override
    public boolean mayBeSlow() {
      return false;
    }

    @Override
    protected void deallocate() {}

    @Override
    public ReferenceCounted touch(Object hint) {
      return this;
    }
  }

  @Before
  public final void setFunctions() {
    ImmutableMap.Builder<String, QueryFunction> builder = ImmutableMap.builder();

    for (QueryFunction queryFunction : ActionGraphQueryEnvironment.FUNCTIONS) {
      builder.put(queryFunction.getName(), queryFunction);
    }

    for (QueryFunction queryFunction : ActionGraphQueryEnvironment.AQUERY_FUNCTIONS) {
      builder.put(queryFunction.getName(), queryFunction);
    }

    functions = builder.buildOrThrow();
    runtimeWrapper.addOptionsClass(AqueryOptions.class);
  }

  @Test
  public void testConstructor_wrongAqueryFilterFormat_throwsError() throws Exception {
    QueryExpression expr =
        QueryExpressionResolver.resolve(
            QueryParser.parse("deps(inputs('abc', //abc))", ParserOptions.DEFAULT), functions);

    assertThrows(
        AqueryActionFilterException.class,
        () -> new AqueryProcessor(expr, TargetPattern.defaultParser()));
  }

  @Test
  public void testConstructor_wrongPatternSyntax_throwsError() throws Exception {
    QueryExpression expr =
        QueryExpressionResolver.resolve(
            QueryParser.parse("inputs('*abc', //abc)", ParserOptions.DEFAULT), functions);

    AqueryActionFilterException thrown =
        assertThrows(
            AqueryActionFilterException.class,
            () -> new AqueryProcessor(expr, TargetPattern.defaultParser()));
    assertThat(thrown).hasMessageThat().contains("Wrong query syntax:");
  }

  @Test
  public void testDmpActionGraphFromSkyframe_wrongOutputFormat_returnsFailure() throws Exception {
    addOptions("--output=text");
    CommandEnvironment env = runtimeWrapper.newCommand(AqueryCommand.class);
    AqueryProcessor aqueryProcessor = new AqueryProcessor(null, TargetPattern.defaultParser());
    BlazeCommandResult result = aqueryProcessor.dumpActionGraphFromSkyframe(env);

    assertThat(result.isSuccess()).isFalse();
    assertThat(result.getDetailedExitCode().getFailureDetail().getActionQuery().getCode())
        .isEqualTo(Code.SKYFRAME_STATE_PREREQ_UNMET);
  }

  @Test
  public void testAquerySkyframeStateProtoNotCutoff() throws Exception {
    // First, prepare and run the build.
    write(
        "x/BUILD",
        """
        genrule(
            name = "x",
            srcs = ["in"],
            # This has the length 10, so it will include a 0x0a / newline character
            # that triggers the cutoff.
            outs = ["1234567890"],
            cmd = "touch $(OUTS)",
        )
        """);
    write("x/in", "");
    buildTarget("//x");

    // Then, run aquery and dump the action graph as of the previous skyframe state.
    addOptions("--output=proto", "--skyframe_state");
    CommandEnvironment env = runtimeWrapper.newCommand(AqueryCommand.class);
    ByteArrayOutputStream stdout = captureStdout(env);

    AqueryProcessor aqueryProcessor = new AqueryProcessor(null, TargetPattern.defaultParser());
    BlazeCommandResult result = aqueryProcessor.dumpActionGraphFromSkyframe(env);
    assertThat(result.isSuccess()).isTrue();

    // Test whether stdout is a valid proto.
    assertThat(stdout.size()).isGreaterThan(0);
    ActionGraphContainer actionGraphContainer =
        ActionGraphContainer.parseFrom(stdout.toByteArray(), ExtensionRegistry.getEmptyRegistry());
    assertThat(actionGraphContainer.getActionsList()).isNotEmpty();
  }

  @Test
  public void testAqueryProgressMessage() throws Exception {
    write(
        "x/BUILD",
        """
        genrule(
            name = "x",
            srcs = ["in"],
            outs = ["out"],
            cmd = "touch $(OUTS)",
        )
        """);
    write("x/in", "");
    buildTarget("//x");

    addOptions("--output=proto", "--skyframe_state");
    CommandEnvironment env = runtimeWrapper.newCommand(AqueryCommand.class);
    ByteArrayOutputStream stdout = captureStdout(env);

    AqueryProcessor aqueryProcessor = new AqueryProcessor(null, TargetPattern.defaultParser());
    BlazeCommandResult result = aqueryProcessor.dumpActionGraphFromSkyframe(env);
    assertThat(result.isSuccess()).isTrue();

    ActionGraphContainer actionGraphContainer =
        ActionGraphContainer.parseFrom(stdout.toByteArray(), ExtensionRegistry.getEmptyRegistry());
    Action genruleAction =
        actionGraphContainer.getActionsList().stream()
            .filter(action -> action.getMnemonic().equals("Genrule"))
            .findFirst()
            .orElseThrow(() -> new AssertionError("No Genrule action found in the action graph."));

    assertThat(genruleAction.getProgressMessage()).contains("Executing genrule //x:x");
  }

  private void setupBrokenPackage() throws Exception {
    write(
        "pkg/BUILD",
        """
        genrule(
            name = "good",
            srcs = ["in.txt"],
            outs = ["out_good.txt"],
            cmd = "touch $(OUTS)",
        )
        genrule(
            name = "bad",
            srcs = ["//nonexistent:missing"],
            outs = ["out_bad.txt"],
            cmd = "touch $(OUTS)",
        )
        """);
    write("pkg/in.txt", "");
  }

  @Test
  public void testAqueryProto_keepGoing_withBrokenTarget() throws Exception {
    setupBrokenPackage();
    ByteArrayOutputStream stdout = captureReporterStdout();

    addOptions("--output=proto", "--keep_going");
    assertThrows(
        BuildFailedException.class, () -> runtimeWrapper.runAqueryExprCommand("//pkg:all"));

    assertThat(stdout.size()).isGreaterThan(0);
    ActionGraphContainer actionGraphContainer =
        ActionGraphContainer.parseFrom(stdout.toByteArray(), ExtensionRegistry.getEmptyRegistry());
    assertThat(actionGraphContainer.getActionsList()).isNotEmpty();
  }

  @Test
  public void testAquerySummary_keepGoing_withBrokenTarget() throws Exception {
    setupBrokenPackage();
    ByteArrayOutputStream stdout = captureReporterStdout();

    addOptions("--output=summary", "--keep_going");
    assertThrows(
        BuildFailedException.class, () -> runtimeWrapper.runAqueryExprCommand("//pkg:all"));

    assertThat(stdout.toString(UTF_8)).contains("Genrule");
  }

  private ByteArrayOutputStream captureReporterStdout() {
    ByteArrayOutputStream stdout = new ByteArrayOutputStream();
    events.addHandler(
        event -> {
          if (event.getKind().equals(EventKind.STDOUT)) {
            try {
              stdout.write(event.getMessageBytes());
            } catch (IOException e) {
              throw new IllegalStateException(e);
            }
          }
        });
    return stdout;
  }

  private ByteArrayOutputStream captureStdout(CommandEnvironment env) {
    ByteArrayOutputStream stdout = new ByteArrayOutputStream();
    env.getReporter()
        .addHandler(
            event -> {
              if (event.getKind().equals(EventKind.STDOUT)) {
                try {
                  stdout.write(event.getMessageBytes());
                } catch (IOException e) {
                  throw new IllegalStateException(e);
                }
              }
            });
    return stdout;
  }

  private void setupTwoOutputsPackage() throws Exception {
    write(
        "test/defs.bzl",
        """
        def _two_outputs_impl(ctx):
            out1 = ctx.actions.declare_file(ctx.label.name + ".out1")
            out2 = ctx.actions.declare_file(ctx.label.name + ".out2")
            ctx.actions.run_shell(
                outputs = [out1],
                command = "echo 1 > " + out1.path,
                mnemonic = "ActionOne",
            )
            ctx.actions.run_shell(
                outputs = [out2],
                command = "echo 2 > " + out2.path,
                mnemonic = "ActionTwo",
            )
            return [
                DefaultInfo(files = depset([out1])),
                OutputGroupInfo(extra = depset([out2])),
            ]

        two_outputs = rule(implementation = _two_outputs_impl)
        """);
    write(
        "test/BUILD",
        """
        load(":defs.bzl", "two_outputs")
        two_outputs(name = "my_target")
        """);
  }

  @Test
  public void testPruneUnusedActionsFalse_emitsAllActions() throws Exception {
    setupTwoOutputsPackage();
    ByteArrayOutputStream stdout = captureReporterStdout();

    addOptions("--output=proto", "--noprune_unused_actions");
    runtimeWrapper.runAqueryExprCommand("//test:my_target");

    ActionGraphContainer actionGraphContainer =
        ActionGraphContainer.parseFrom(stdout.toByteArray(), ExtensionRegistry.getEmptyRegistry());
    ImmutableList<String> mnemonics =
        actionGraphContainer.getActionsList().stream()
            .map(Action::getMnemonic)
            .collect(toImmutableList());
    assertThat(mnemonics).containsExactly("ActionOne", "ActionTwo");
  }

  @Test
  public void testPruneUnusedActionsTrue_prunesUnusedActions() throws Exception {
    setupTwoOutputsPackage();
    ByteArrayOutputStream stdout = captureReporterStdout();

    addOptions("--output=proto", "--prune_unused_actions");
    runtimeWrapper.runAqueryExprCommand("//test:my_target");

    ActionGraphContainer actionGraphContainer =
        ActionGraphContainer.parseFrom(stdout.toByteArray(), ExtensionRegistry.getEmptyRegistry());
    ImmutableList<String> mnemonics =
        actionGraphContainer.getActionsList().stream()
            .map(Action::getMnemonic)
            .collect(toImmutableList());
    assertThat(mnemonics).containsExactly("ActionOne");
  }

  @Test
  public void testPruneUnusedActionsTrue_withOutputGroups_prunesActionsNotInOutputGroup()
      throws Exception {
    setupTwoOutputsPackage();
    ByteArrayOutputStream stdout = captureReporterStdout();

    addOptions("--output=proto", "--prune_unused_actions", "--output_groups=extra");
    runtimeWrapper.runAqueryExprCommand("//test:my_target");

    ActionGraphContainer actionGraphContainer =
        ActionGraphContainer.parseFrom(stdout.toByteArray(), ExtensionRegistry.getEmptyRegistry());
    ImmutableList<String> mnemonics =
        actionGraphContainer.getActionsList().stream()
            .map(Action::getMnemonic)
            .collect(toImmutableList());
    assertThat(mnemonics).containsExactly("ActionTwo");
  }

  @Test
  public void testPruneUnusedActionsTrue_textOutput_prunesUnusedActions() throws Exception {
    setupTwoOutputsPackage();
    ByteArrayOutputStream stdout = captureReporterStdout();

    addOptions("--output=text", "--prune_unused_actions");
    runtimeWrapper.runAqueryExprCommand("//test:my_target");

    String outputText = stdout.toString(UTF_8);
    assertThat(outputText).contains("ActionOne");
    assertThat(outputText).doesNotContain("ActionTwo");
  }

  @Test
  public void testPruneUnusedActionsTrue_summaryOutput_prunesUnusedActions() throws Exception {
    setupTwoOutputsPackage();
    ByteArrayOutputStream stdout = captureReporterStdout();

    addOptions("--output=summary", "--prune_unused_actions");
    runtimeWrapper.runAqueryExprCommand("//test:my_target");

    String outputText = stdout.toString(UTF_8);
    assertThat(outputText).contains("ActionOne");
    assertThat(outputText).doesNotContain("ActionTwo");
  }

  @Test
  public void testPruneUnusedActions_depsQuery_prunesTransitiveUnusedActions() throws Exception {
    write(
        "deps_test/defs.bzl",
        """
        def _dep_rule_impl(ctx):
            out1 = ctx.actions.declare_file(ctx.label.name + ".out1")
            out2 = ctx.actions.declare_file(ctx.label.name + ".out2")
            ctx.actions.run_shell(
                outputs = [out1],
                command = "echo 1 > " + out1.path,
                mnemonic = "DepUsedAction",
            )
            ctx.actions.run_shell(
                outputs = [out2],
                command = "echo 2 > " + out2.path,
                mnemonic = "DepUnusedAction",
            )
            return [DefaultInfo(files = depset([out1]))]

        dep_rule = rule(implementation = _dep_rule_impl)

        def _top_rule_impl(ctx):
            out = ctx.actions.declare_file(ctx.label.name + ".out")
            inputs = ctx.files.deps
            ctx.actions.run_shell(
                inputs = inputs,
                outputs = [out],
                command = "cat " + " ".join([f.path for f in inputs]) + " > " + out.path,
                mnemonic = "TopAction",
            )
            return [DefaultInfo(files = depset([out]))]

        top_rule = rule(
            implementation = _top_rule_impl,
            attrs = {"deps": attr.label_list()},
        )
        """);
    write(
        "deps_test/BUILD",
        """
        load(":defs.bzl", "dep_rule", "top_rule")
        dep_rule(name = "dep_target")
        top_rule(name = "top_target", deps = [":dep_target"])
        """);

    ByteArrayOutputStream stdout = captureReporterStdout();
    addOptions("--output=proto", "--prune_unused_actions");
    runtimeWrapper.runAqueryExprCommand("deps(//deps_test:top_target)", "//deps_test:top_target");

    ActionGraphContainer actionGraphContainer =
        ActionGraphContainer.parseFrom(stdout.toByteArray(), ExtensionRegistry.getEmptyRegistry());
    ImmutableList<String> mnemonics =
        actionGraphContainer.getActionsList().stream()
            .map(Action::getMnemonic)
            .collect(toImmutableList());
    assertThat(mnemonics).containsExactly("TopAction", "DepUsedAction");
  }

  @Test
  public void testDumpActionGraphFromSkyframe_pruneUnusedActionsTrue_returnsFailure()
      throws Exception {
    addOptions("--output=proto", "--prune_unused_actions", "--skyframe_state");
    CommandEnvironment env = runtimeWrapper.newCommand(AqueryCommand.class);
    AqueryProcessor aqueryProcessor = new AqueryProcessor(null, TargetPattern.defaultParser());
    BlazeCommandResult result = aqueryProcessor.dumpActionGraphFromSkyframe(env);

    assertThat(result.isSuccess()).isFalse();
    assertThat(result.getDetailedExitCode().getFailureDetail().getActionQuery().getCode())
        .isEqualTo(Code.SKYFRAME_STATE_PREREQ_UNMET);
  }

  @Test
  public void testAquery_treeArtifactInputWithMapEachAndExpandDirectories_bypassesMapEach()
      throws Exception {
    write(
        "tree_test/defs.bzl",
        """
        def _get_path(file):
            if file.is_directory:
                fail("we should never see directory in map_each when expand_directories is true")
            return file.path

        def _impl(ctx):
            dir = ctx.actions.declare_directory("dir")
            ctx.actions.run_shell(outputs = [dir], command = "touch %s/file" % dir.path)

            file = ctx.actions.declare_file(ctx.label.name + ".out")
            args = ctx.actions.args()
            args.add_all([dir], map_each = _get_path)
            ctx.actions.run_shell(
                inputs = [dir],
                outputs = [file],
                command = 'echo "$@" > %s' % file.path,
                arguments = [args],
            )
            return DefaultInfo(files = depset([file]))

        r = rule(implementation = _impl)
        """);
    write(
        "tree_test/BUILD",
        """
        load(":defs.bzl", "r")

        r(name = "a")
        """);

    ByteArrayOutputStream stdout = captureReporterStdout();
    addOptions("--output=text", "--include_commandline=true");
    runtimeWrapper.runAqueryExprCommand("//tree_test:a");

    String outputText = stdout.toString(UTF_8);
    assertThat(outputText).contains("tree_test/dir");
    assertThat(outputText).doesNotContain("we should never see");
  }

  private void setupParamFilesPackage() throws Exception {
    write(
        "params/defs.bzl",
        """
        def _fail(_):
            fail("cannot expand")

        def _impl(ctx):
            args = ctx.actions.args()
            args.add_all(["param_content"], map_each = _fail if ctx.attr.broken else None)
            params = ctx.actions.declare_file(ctx.label.name + ".params")
            ctx.actions.write(params, args)
            outs = [ctx.actions.declare_file(ctx.label.name + ".out" + i) for i in ["1", "2"]]
            for out in outs:
                ctx.actions.run_shell(
                    inputs = [params],
                    outputs = [out],
                    command = "touch " + out.path,
                )
            return DefaultInfo(files = depset(outs))

        r = rule(implementation = _impl, attrs = {"broken": attr.bool()})
        """);
    write(
        "params/BUILD",
        """
        load(":defs.bzl", "r")

        r(name = "good")

        r(name = "bad", broken = True)
        """);
    getRuntime().getCommandMap().put("aquery", new AqueryCommand());
  }

  private BlazeCommandResult aqueryWithParamFiles(
      ImmutableList<String> baseOptions,
      String expr,
      String format,
      String keepGoing,
      RecordingOutErr outErr)
      throws Exception {
    return new BlazeCommandDispatcher(getRuntime())
        .exec(
            ImmutableList.<String>builder()
                .add("aquery")
                .addAll(baseOptions)
                .add("--include_param_files", "--output=" + format, keepGoing, expr)
                .build(),
            "test",
            outErr);
  }

  @Test
  public void testIncludeParamFiles_failingParamFileFilteredOut_succeeds() throws Exception {
    setupParamFilesPackage();
    ImmutableList<String> baseOptions = runtimeWrapper.getOptions();

    for (String format : ImmutableList.of("text", "jsonproto", "streamed_proto")) {
      RecordingOutErr outErr = new RecordingOutErr();
      BlazeCommandResult result =
          aqueryWithParamFiles(
              baseOptions,
              "outputs('.*/good.out.*', //params:all)",
              format,
              "--nokeep_going",
              outErr);

      assertWithMessage(outErr.errAsLatin1()).that(result.isSuccess()).isTrue();
      // Both consumers show the content, although the write action is filtered out.
      assertThat(outErr.outAsLatin1()).containsMatch("(?s)param_content.*param_content");
    }
  }

  @Test
  public void testIncludeParamFiles_failingParamFileUsedBySelectedAction_fails() throws Exception {
    setupParamFilesPackage();
    ImmutableList<String> baseOptions = runtimeWrapper.getOptions();

    for (String format : ImmutableList.of("text", "jsonproto", "streamed_proto")) {
      for (String keepGoing : ImmutableList.of("--nokeep_going", "--keep_going")) {
        BlazeCommandResult result =
            aqueryWithParamFiles(
                baseOptions,
                "outputs('.*/bad.out.*', //params:all)",
                format,
                keepGoing,
                new RecordingOutErr());

        assertThat(result.isSuccess()).isFalse();
        assertThat(result.getFailureDetail().getMessage()).contains("cannot expand");
      }
    }
  }

  @Test
  public void testMaxQueryExpressionDepthExceededFails() throws Exception {
    write(
        "depth_test/defs.bzl",
        """
        def _write_impl(ctx):
            out = ctx.actions.declare_file(ctx.label.name + ".out")
            ctx.actions.write(output = out, content = "hello")
            return [DefaultInfo(files = depset([out]))]

        write_rule = rule(implementation = _write_impl)
        """);
    write(
        "depth_test/BUILD",
        """
        load(":defs.bzl", "write_rule")

        write_rule(name = "my_target")
        """);
    getRuntime().getCommandMap().put("aquery", new AqueryCommand());
    BlazeCommandDispatcher dispatcher = new BlazeCommandDispatcher(getRuntime());
    RecordingOutErr outErr = new RecordingOutErr();

    BlazeCommandResult result =
        dispatcher.exec(
            ImmutableList.<String>builder()
                .add("aquery")
                .addAll(runtimeWrapper.getOptions())
                .add("--max_query_expression_depth=1", "deps(deps(//depth_test:my_target))")
                .build(),
            "test",
            outErr);

    assertThat(result.isSuccess()).isFalse();
    assertThat(result.getDetailedExitCode().getFailureDetail().getActionQuery().getCode())
        .isEqualTo(Code.EXPRESSION_PARSE_FAILURE);
    assertThat(result.getDetailedExitCode().getFailureDetail().getMessage())
        .contains("query exceeds maximum nesting depth of 1");
  }

  @Test
  public void testMaxQueryExpressionDepthWithinLimitSucceeds() throws Exception {
    write(
        "depth_test/defs.bzl",
        """
        def _write_impl(ctx):
            out = ctx.actions.declare_file(ctx.label.name + ".out")
            ctx.actions.write(output = out, content = "hello")
            return [DefaultInfo(files = depset([out]))]

        write_rule = rule(implementation = _write_impl)
        """);
    write(
        "depth_test/BUILD",
        """
        load(":defs.bzl", "write_rule")

        write_rule(name = "my_target")
        """);
    getRuntime().getCommandMap().put("aquery", new AqueryCommand());
    BlazeCommandDispatcher dispatcher = new BlazeCommandDispatcher(getRuntime());
    RecordingOutErr outErr = new RecordingOutErr();

    BlazeCommandResult result =
        dispatcher.exec(
            ImmutableList.<String>builder()
                .add("aquery")
                .addAll(runtimeWrapper.getOptions())
                .add("--max_query_expression_depth=2", "deps(deps(//depth_test:my_target))")
                .build(),
            "test",
            outErr);

    assertThat(result.isSuccess()).isTrue();
    assertThat(outErr.outAsLatin1()).contains("FileWrite");
  }

  @Test
  public void testOutputWriteFailureFailsAcrossFormatsAndKeepGoing() throws Exception {
    write(
        "io_err_test/BUILD",
        """
        genrule(
            name = "a",
            outs = ["a.txt"],
            cmd = "echo a > $@",
        )
        """);
    getRuntime().getCommandMap().put("aquery", new AqueryCommand());

    ImmutableList<String> formats =
        ImmutableList.of(
            "proto", "streamed_proto", "textproto", "jsonproto", "text", "commands", "summary");

    ImmutableList<String> baseOptions = runtimeWrapper.getOptions();
    for (String format : formats) {
      assertOutputWriteFails(baseOptions, ImmutableList.of("--output=" + format, "--keep_going"));
    }
    assertOutputWriteFails(baseOptions, ImmutableList.of("--output=text", "--nokeep_going"));
  }

  @Test
  public void testStreamedOutputWriteFailureUnblocksProducerUnderBackpressure() throws Exception {
    CountDownLatch consumerInWrite = new CountDownLatch(1);
    CountDownLatch releaseConsumer = new CountDownLatch(1);
    OutputStream failingOut =
        new OutputStream() {
          @Override
          public void write(int b) throws IOException {
            consumerInWrite.countDown();
            try {
              releaseConsumer.await();
            } catch (InterruptedException e) {
              Thread.currentThread().interrupt();
            }
            throw new IOException("disk full");
          }
        };
    StreamedConsumingOutputHandler handler =
        new StreamedConsumingOutputHandler(
            OutputType.DELIMITED_BINARY,
            failingOut,
            CodedOutputStream.newInstance(failingOut),
            /* maxQueueSize= */ 1);
    ExecutorService executor = Executors.newSingleThreadExecutor();
    Thread blockedProducer = new Thread(() -> handler.outputAction(Action.getDefaultInstance()));
    try {
      Future<Void> consumerFuture = executor.submit(handler.startConsumer());
      handler.outputAction(Action.getDefaultInstance());
      assertThat(consumerInWrite.await(10, SECONDS)).isTrue();
      // Consumer is blocked inside write #1; fill the single slot, then park a second producer.
      handler.outputAction(Action.getDefaultInstance());
      blockedProducer.start();
      while (blockedProducer.getState() != Thread.State.WAITING) {
        Thread.yield();
      }

      releaseConsumer.countDown();
      blockedProducer.join(10_000);
      assertThat(blockedProducer.isAlive()).isFalse();
      handler.stopConsumer(/* discardRemainingTasks= */ false);
      ExecutionException thrown =
          assertThrows(ExecutionException.class, () -> consumerFuture.get(10, SECONDS));
      assertThat(thrown).hasCauseThat().isInstanceOf(IOException.class);
      assertThat(thrown).hasCauseThat().hasMessageThat().contains("disk full");
    } finally {
      releaseConsumer.countDown();
      blockedProducer.interrupt();
      executor.shutdownNow();
    }
  }

  private void assertOutputWriteFails(
      ImmutableList<String> baseOptions, ImmutableList<String> extraFlags) throws Exception {
    BlazeCommandDispatcher dispatcher = new BlazeCommandDispatcher(getRuntime());
    BlazeCommandResult result =
        dispatcher.exec(
            ImmutableList.<String>builder()
                .add("aquery")
                .addAll(baseOptions)
                .addAll(extraFlags)
                .add("--output_file=" + FAILING_OUTPUT_FILE, "//io_err_test:a")
                .build(),
            "test",
            new RecordingOutErr());
    assertThat(result.isSuccess()).isFalse();
    assertThat(result.getExitCode().getNumericExitCode()).isEqualTo(36);
    assertThat(result.getDetailedExitCode().getFailureDetail().getQuery().getCode())
        .isEqualTo(Query.Code.OUTPUT_FORMATTER_IO_EXCEPTION);
    assertThat(result.getDetailedExitCode().getFailureDetail().getMessage()).contains("disk full");
  }

  @Test
  public void testAqueryDumpAfterBuild_addsLocalFileToBuildToolLogs() throws Exception {
    write("aquery_dump_test/BUILD", "genrule(name = 'a', outs = ['a.out'], cmd = 'touch $@')");
    addOptions(
        "--experimental_aquery_dump_after_build_format=proto",
        "--experimental_aquery_dump_after_build_output_file=dump.proto");

    BuildResult result = buildTarget("//aquery_dump_test:a");

    Path expectedDumpPath = getOutputBase().getRelative("dump.proto");
    assertThat(expectedDumpPath.exists()).isTrue();
    assertThat(result.getBuildToolLogCollection().getLocalFiles())
        .containsExactly(
            new LogFileEntry(
                "dump.proto",
                new LocalFile(
                    expectedDumpPath,
                    LocalFileType.LOG,
                    LocalFileCompression.NONE,
                    /* artifactMetadata= */ null)));
  }

  @Test
  public void testAqueryDumpAfterBuild_streaming_addsUriFutureToBuildToolLogs() throws Exception {
    write("aquery_dump_test/BUILD", "genrule(name = 'a', outs = ['a.out'], cmd = 'touch $@')");
    addOptions(
        "--experimental_aquery_dump_after_build_format=proto",
        "--experimental_stream_log_file_uploads",
        "--experimental_build_event_upload_strategy=test_streaming");

    BuildResult result = buildTarget("//aquery_dump_test:a");

    assertThat(result.getBuildToolLogCollection().getLocalFiles()).isEmpty();
    BuildToolLogs buildToolLogs = result.getBuildToolLogCollection().toEvent();
    BuildEventStreamProtos.BuildEvent event =
        buildToolLogs.asStreamProto(
            new BuildEventContext() {
              @Override
              public PathConverter pathConverter() {
                return PathConverter.NO_CONVERSION;
              }

              @Override
              public ArtifactGroupNamer artifactGroupNamer() {
                throw new UnsupportedOperationException();
              }

              @Override
              public BuildEventProtocolOptions getOptions() {
                throw new UnsupportedOperationException();
              }
            });
    assertThat(event.getBuildToolLogs().getLogList())
        .containsExactly(
            BuildEventStreamProtos.File.newBuilder()
                .setName("aquery_dump.proto")
                .setUri("mem://aquery_dump.proto")
                .build());
    assertThat(
            ActionGraphContainer.parseFrom(
                    streamedDumpOutput.toByteArray(), ExtensionRegistry.getEmptyRegistry())
                .getActionsList())
        .isNotEmpty();
  }
}
