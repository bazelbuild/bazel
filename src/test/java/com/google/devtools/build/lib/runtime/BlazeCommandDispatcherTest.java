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
package com.google.devtools.build.lib.runtime;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.truth.extensions.proto.ProtoTruth.assertThat;
import static java.nio.charset.StandardCharsets.US_ASCII;
import static java.util.Arrays.asList;
import static java.util.concurrent.TimeUnit.SECONDS;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.Lists;
import com.google.common.eventbus.Subscribe;
import com.google.common.testing.GcFinalization;
import com.google.common.util.concurrent.SettableFuture;
import com.google.common.util.concurrent.Uninterruptibles;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.analysis.ServerDirectories;
import com.google.devtools.build.lib.analysis.config.CoreOptions;
import com.google.devtools.build.lib.bugreport.BugReport;
import com.google.devtools.build.lib.bugreport.BugReporter;
import com.google.devtools.build.lib.buildeventstream.BuildToolLogs.LogFileEntry;
import com.google.devtools.build.lib.buildtool.BuildResult;
import com.google.devtools.build.lib.buildtool.buildevent.MainRepoMappingComputationStartingEvent;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.events.EventKind;
import com.google.devtools.build.lib.events.Reporter;
import com.google.devtools.build.lib.packages.semantics.BuildLanguageOptions;
import com.google.devtools.build.lib.pkgcache.PackageOptions;
import com.google.devtools.build.lib.profiler.MemoryProfiler;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.rules.repository.RepositoryDirectoryValue;
import com.google.devtools.build.lib.runtime.CommandDispatcher.UiVerbosity;
import com.google.devtools.build.lib.runtime.proto.InvocationPolicyOuterClass.InvocationPolicy;
import com.google.devtools.build.lib.server.FailureDetails;
import com.google.devtools.build.lib.server.FailureDetails.BuildProgress;
import com.google.devtools.build.lib.server.FailureDetails.BuildProgress.Code;
import com.google.devtools.build.lib.server.FailureDetails.Crash;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.server.FailureDetails.Spawn;
import com.google.devtools.build.lib.server.IdleTask;
import com.google.devtools.build.lib.skyframe.DiffAwareness;
import com.google.devtools.build.lib.skyframe.PrecomputedValue;
import com.google.devtools.build.lib.testutil.MoreAsserts;
import com.google.devtools.build.lib.testutil.Scratch;
import com.google.devtools.build.lib.testutil.TestConstants;
import com.google.devtools.build.lib.testutil.TestThread;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.util.AbruptExitException;
import com.google.devtools.build.lib.util.DetailedExitCode;
import com.google.devtools.build.lib.util.ExitCode;
import com.google.devtools.build.lib.util.io.OutErr;
import com.google.devtools.build.lib.util.io.RecordingOutErr;
import com.google.devtools.build.lib.vfs.ModifiedFileSet;
import com.google.devtools.common.options.Converter;
import com.google.devtools.common.options.Option;
import com.google.devtools.common.options.OptionDocumentationCategory;
import com.google.devtools.common.options.OptionEffectTag;
import com.google.devtools.common.options.OptionsBase;
import com.google.devtools.common.options.OptionsClass;
import com.google.devtools.common.options.OptionsParser;
import com.google.devtools.common.options.OptionsParsingException;
import com.google.devtools.common.options.OptionsParsingResult;
import com.google.devtools.common.options.OptionsProvider;
import java.io.IOException;
import java.io.PrintStream;
import java.lang.ref.WeakReference;
import java.time.Duration;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Supplier;
import javax.annotation.Nullable;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests {@link BlazeCommandDispatcher}. */
@RunWith(JUnit4.class)
public final class BlazeCommandDispatcherTest {
  private final Scratch scratch = new Scratch();
  private BlazeRuntime runtime;
  private final RecordingOutErr outErr = new RecordingOutErr();
  private final FooCommand foo = new FooCommand();
  private final BarCommand bar = new BarCommand();
  private Map<String, String> clientEnv;
  private AbruptExitException errorOnAfterCommand;

  @Before
  public void initializeRuntime() throws Exception {
    initializeRuntimeInternal();
  }

  @After
  public void cleanUp() {
    BugReport.maybePropagateLastCrashIfInTest();
  }

  private void initializeRuntimeInternal(BlazeModule... additionalModules) throws Exception {
    String productName = TestConstants.PRODUCT_NAME;
    ServerDirectories serverDirectories =
        new ServerDirectories(
            scratch.dir("install_base"), scratch.dir("output_base"), scratch.dir("user_root"));
    OptionsParsingResult startupOptionsProvider =
        OptionsParser.builder().optionsClasses(BlazeServerStartupOptions.class).build();
    // no ConfiguredTargetFactory is needed for testing command dispatch
    BlazeRuntime.Builder builder =
        new BlazeRuntime.Builder()
            .setFileSystem(scratch.getFileSystem())
            .setServerDirectories(serverDirectories)
            .setProductName(productName)
            .setStartupOptionsProvider(startupOptionsProvider)
            .addBlazeModule(
                new BlazeModule() {
                  @Override
                  public void beforeCommand(CommandEnvironment env) {
                    clientEnv = env.getClientEnv();
                  }

                  @Override
                  public void afterCommand() throws AbruptExitException {
                    if (errorOnAfterCommand != null) {
                      throw errorOnAfterCommand;
                    }
                  }
                });
    for (BlazeModule module : additionalModules) {
      builder.addBlazeModule(module);
    }
    this.runtime = builder.build();

    BlazeDirectories directories =
        new BlazeDirectories(
            serverDirectories,
            scratch.dir("scratch"),
            productName);
    runtime.initWorkspace(directories, /*binTools=*/null);
    errorOnAfterCommand = null;
  }

  @After
  public void stopProfilers() throws Exception {
    // Needs to be done because we are simulating crashes but keeping the jvm alive.
    Profiler.instance().stop();
    MemoryProfiler.instance().stop();
  }

  /** Options for {@link FooCommand}. */
  @OptionsClass
  public abstract static class FooOptions extends OptionsBase {

    @Option(
        name = "success",
        documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
        effectTags = {OptionEffectTag.NO_OP},
        defaultValue = "true")
    public abstract boolean getExitStatus();

    @Option(
        name = "stdout",
        documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
        effectTags = {OptionEffectTag.NO_OP},
        defaultValue = "")
    public abstract String getStdout();

    @Option(
        name = "stderr",
        documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
        effectTags = {OptionEffectTag.NO_OP},
        defaultValue = "")
    public abstract String getStderr();
  }

  @Command(name = "foo", options = {FooOptions.class},
           shortDescription = "", help = "")
  private static class FooCommand implements BlazeCommand {

    @Override
    public BlazeCommandResult exec(CommandEnvironment env, OptionsParsingResult options) {
      FooOptions fooOptions = options.getOptions(FooOptions.class);
      env.getReporter().getOutErr().printOut(fooOptions.getStdout());
      env.getReporter().getOutErr().printErr(fooOptions.getStderr());
      if (fooOptions.getExitStatus()) {
        return BlazeCommandResult.success();
      } else {
        return BlazeCommandResult.failureDetail(
            FailureDetail.newBuilder()
                .setSpawn(Spawn.newBuilder().setCode(Spawn.Code.NON_ZERO_EXIT))
                .build());
      }
    }

  }

  @Command(name = "bar", shortDescription = "", help = "")
  private static class BarCommand implements BlazeCommand {

    @Override
    public BlazeCommandResult exec(CommandEnvironment env, OptionsParsingResult options) {
      env.getReporter().getOutErr().printOut("Hello, bar.\n");
      return BlazeCommandResult.success();
    }

  }

  private abstract static class AnsiTestingCommand implements BlazeCommand {
    public static final String ANSI_CODE = "\u001B[34mFoo";

    @Override
    public BlazeCommandResult exec(CommandEnvironment env, OptionsParsingResult options) {
      OutErr outErr = env.getReporter().getOutErr();
      try {
        env.getReporter().switchToAnsiAllowingHandler();
        byte[] ansiBytes = ANSI_CODE.getBytes(US_ASCII);
        env.getReporter().handle(Event.of(EventKind.STDOUT, null, ansiBytes));
        outErr.getOutputStream().flush();
        outErr.getErrorStream().flush();
      } catch (IOException e) {
        return BlazeCommandResult.failureDetail(
            FailureDetail.newBuilder().setCrash(Crash.getDefaultInstance()).build());
      }

      return BlazeCommandResult.success();
    }

  }

  @Command(name = "binary", binaryStdOut = true, shortDescription = "", help = "")
  private static class BinaryCommand extends AnsiTestingCommand {
    // Same logic as AsciiCommand, but binary.
  }

  @Command(name = "ascii", shortDescription = "", help = "")
  private static class AsciiCommand extends AnsiTestingCommand {
    // Same logic as BinaryCommand, but not binary.
  }

  @Test
  public void testOutErrorAndExitStatus() throws Exception {
    runtime.overrideCommands(ImmutableList.of(foo));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);
    String[] args = {"foo", "--stdout=Hello, out.",
                     "--stderr=Hello, err.", "--success=false"};
    BlazeCommandResult result = dispatch.exec(Arrays.asList(args), "test", outErr);
    assertThat(outErr.outAsLatin1()).endsWith("Hello, out.");
    assertThat(outErr.errAsLatin1()).endsWith("Hello, err.");
    assertThat(result.getExitCode()).isEqualTo(ExitCode.BUILD_FAILURE);
  }

  @Test
  public void testExecReportsHardCrashStatus() throws Exception {
    CommandCompleteRecordingCommand crashCommand =
        new CommandCompleteRecordingCommand(
            () -> {
              throw new OutOfMemoryError("oom message");
            });
    runtime.overrideCommands(ImmutableList.of(crashCommand));
    BlazeCommandDispatcher dispatch =
        new BlazeCommandDispatcher(runtime, BugReporter.defaultInstance());

    BlazeCommandResult directResult =
        dispatch.exec(ImmutableList.of("testcommand"), "clientdesc", outErr);
    // Crashes from main thread don't interrupt main thread.
    assertThat(Thread.currentThread().isInterrupted()).isFalse();

    CommandCompleteEvent commandCompleteEvent =
        crashCommand.commandCompleteEvent.get(TestUtils.WAIT_TIMEOUT_SECONDS, SECONDS);
    DetailedExitCode exitCode = commandCompleteEvent.getExitCode();
    assertThat(exitCode.getExitCode()).isEqualTo(ExitCode.OOM_ERROR);
    assertThat(exitCode.getFailureDetail()).isNotNull();
    FailureDetails.Crash crash = exitCode.getFailureDetail().getCrash();
    assertThat(crash.getCode()).isEqualTo(FailureDetails.Crash.Code.CRASH_OOM);
    assertThat(crash.getCausesCount()).isEqualTo(1);
    assertThat(crash.getCauses(0).getMessage()).isEqualTo("oom message");
    assertThat(crash.getCauses(0).getStackTrace(0)).contains("BlazeCommandDispatcherTest.java");
    assertThat(directResult.getExitCode()).isEqualTo(ExitCode.OOM_ERROR);
    assertThat(directResult.shutdown()).isTrue();
    assertThat(BugReport.getAndResetLastCrashingThrowableIfInTest())
        .isInstanceOf(OutOfMemoryError.class);
  }

  @Test
  public void crashPreventsNewCommand() throws Exception {
    CountDownLatch commandStarted = new CountDownLatch(1);
    BlazeCommand hangingCommand =
        new CommandCompleteRecordingCommand(
            () -> {
              commandStarted.countDown();
              try {
                Thread.sleep(TestUtils.WAIT_TIMEOUT_MILLISECONDS);
              } catch (InterruptedException e) {
                return BlazeCommandResult.detailedExitCode(
                    DetailedExitCode.of(
                        FailureDetail.newBuilder()
                            .setInterrupted(
                                FailureDetails.Interrupted.newBuilder()
                                    .setCode(FailureDetails.Interrupted.Code.INTERRUPTED))
                            .build()));
              }
              throw new IllegalStateException("Should have been interrupted");
            });

    CountDownLatch crashStarted = new CountDownLatch(1);
    CountDownLatch waitToFinishOnCrash = new CountDownLatch(1);
    initializeRuntimeInternal(
        new BlazeModule() {
          @Override
          public void blazeShutdownOnCrash(DetailedExitCode exitCode) {
            crashStarted.countDown();
            Uninterruptibles.awaitUninterruptibly(waitToFinishOnCrash);
          }
        });
    runtime.overrideCommands(ImmutableList.of(hangingCommand));
    BlazeCommandDispatcher dispatch =
        new BlazeCommandDispatcher(runtime, BugReporter.defaultInstance());

    AtomicReference<BlazeCommandResult> directResult = new AtomicReference<>();
    TestThread commandThread =
        new TestThread(
            () ->
                directResult.set(
                    dispatch.exec(ImmutableList.of("testcommand"), "clientdesc", outErr)));
    commandThread.start();

    assertThat(commandStarted.await(TestUtils.WAIT_TIMEOUT_SECONDS, SECONDS)).isTrue();

    DetailedExitCode crashExitCode =
        DetailedExitCode.of(
            FailureDetail.newBuilder()
                .setMessage("crash oom message")
                .setCrash(Crash.newBuilder().setCode(Crash.Code.CRASH_OOM))
                .build());
    TestThread crashThread = new TestThread(() -> runtime.cleanUpForCrash(crashExitCode));
    crashThread.start();

    assertThat(crashStarted.await(TestUtils.WAIT_TIMEOUT_SECONDS, SECONDS)).isTrue();
    commandThread.joinAndAssertState(TestUtils.WAIT_TIMEOUT_MILLISECONDS);
    assertThat(directResult.get().getDetailedExitCode()).isSameInstanceAs(crashExitCode);

    RecordingOutErr recordingOutErr = new RecordingOutErr();
    String errorMessage = TestConstants.PRODUCT_NAME + " is crashing: crash oom message";

    assertThat(
            dispatch
                .exec(ImmutableList.of("testcommand"), "clientdesc", recordingOutErr)
                .getDetailedExitCode()
                .getFailureDetail())
        .isEqualTo(
            FailureDetails.FailureDetail.newBuilder()
                .setCommand(
                    FailureDetails.Command.newBuilder()
                        .setCode(FailureDetails.Command.Code.PREVIOUSLY_SHUTDOWN))
                .setMessage(errorMessage)
                .build());
    assertThat(recordingOutErr.errAsLatin1()).contains(errorMessage);

    assertThat(crashThread.isAlive()).isTrue();

    waitToFinishOnCrash.countDown();

    crashThread.joinAndAssertState(TestUtils.WAIT_TIMEOUT_MILLISECONDS);
  }

  @Test
  public void testExecReportsStatus() throws Exception {
    FailureDetail failureDetail =
        FailureDetail.newBuilder()
            .setSpawn(Spawn.newBuilder().setCode(Spawn.Code.NON_ZERO_EXIT))
            .build();
    CommandCompleteRecordingCommand crashCommand =
        new CommandCompleteRecordingCommand(() -> BlazeCommandResult.failureDetail(failureDetail));
    runtime.overrideCommands(ImmutableList.of(crashCommand));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);

    BlazeCommandResult directResult =
        dispatch.exec(ImmutableList.of("testcommand"), "clientdesc", outErr);

    CommandCompleteEvent commandCompleteEvent =
        crashCommand.commandCompleteEvent.get(TestUtils.WAIT_TIMEOUT_SECONDS, SECONDS);
    assertThat(commandCompleteEvent.getExitCode()).isEqualTo(DetailedExitCode.of(failureDetail));
    assertThat(directResult.shutdown()).isFalse();
  }

  @Test
  public void testClientEnv() throws Exception {
    runtime.overrideCommands(ImmutableList.of(foo));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);
    String[] args = {"foo", "--client_env=V1=val1", "--client_env=V2=",  "--client_env=V3=val3"};
    dispatch.exec(Arrays.asList(args), "test", outErr);
    assertThat(clientEnv).containsExactly("V1", "val1", "V2", "", "V3", "val3");
  }

  @Test
  public void testClientEnvEmpty() throws Exception {
    runtime.overrideCommands(ImmutableList.of(foo));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);
    String[] args = {"foo"};
    dispatch.exec(Arrays.asList(args), "test", outErr);
    assertThat(clientEnv).isEmpty();
  }

  @Test
  public void testAfterCommandCanModifyExitStatus() throws Exception {
    DetailedExitCode detailedExitCode =
        DetailedExitCode.of(
            FailureDetail.newBuilder()
                .setMessage("afterCommandError")
                .setBuildProgress(
                    BuildProgress.newBuilder().setCode(Code.BES_UPLOAD_LOCAL_FILE_ERROR))
                .build());
    errorOnAfterCommand = new AbruptExitException(detailedExitCode);
    runtime.overrideCommands(ImmutableList.of(foo));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);
    BlazeCommandResult result =
        dispatch.exec(Arrays.asList("foo", "--success=true"), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.TRANSIENT_BUILD_EVENT_SERVICE_UPLOAD_ERROR);
    assertThat(result.getDetailedExitCode()).isEqualTo(detailedExitCode);
    assertThat(outErr.errAsLatin1()).contains("afterCommandError");
  }

  @Test
  public void testMultipleCommands() throws Exception {
    runtime.overrideCommands(ImmutableList.of(foo, bar));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);

    dispatch.exec(asList("foo", "--stdout=Hello, foo."), "test", outErr);
    assertThat(outErr.outAsLatin1()).isEqualTo("Hello, foo.");
    outErr.reset();
    dispatch.exec(asList("bar"), "test", outErr);
    assertThat(outErr.outAsLatin1()).isEqualTo("Hello, bar.\n");
  }

  @Command(name = "block", help = "", shortDescription = "")
  private static class BlockCommand implements BlazeCommand {
    private final CountDownLatch waitLatch = new CountDownLatch(1);
    private final CountDownLatch started = new CountDownLatch(1);

    void unblock() {
      waitLatch.countDown();
    }

    void awaitRunning() throws InterruptedException {
      started.await();
    }

    @Override
    public BlazeCommandResult exec(CommandEnvironment env, OptionsParsingResult options) {
      started.countDown();
      try {
        waitLatch.await();
      } catch (InterruptedException e) {
        Thread.currentThread().interrupt();
        throw new IllegalStateException("Should not have been interrupted");
      }
      return BlazeCommandResult.success();
    }
  }

  @Test
  public void testConcurrentCommandsWaitForLock() throws Exception {
    BlockCommand blockCommand = new BlockCommand();
    runtime.overrideCommands(ImmutableList.of(bar, blockCommand));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime, /*serverPid=*/ 42);

    Thread blockCommandThread =
        new TestThread(
            () ->
                dispatch.exec(ImmutableList.of("block"), "blocking client", new RecordingOutErr()));
    TestThread blockedCommandThread =
        new TestThread(
            () ->
                dispatch.exec(
                    InvocationPolicy.getDefaultInstance(),
                    ImmutableList.of("bar"),
                    outErr,
                    Duration.ofMillis(Long.MAX_VALUE),
                    UiVerbosity.NORMAL,
                    "test client",
                    runtime.getClock().currentTimeMillis(),
                    /* startupOptionsTaggedWithBazelRc= */ Optional.empty(),
                    /* idleTaskResultsSupplier= */ () -> ImmutableList.of(),
                    /* commandExtensions= */ ImmutableList.of(),
                    /* commandExtensionReporter= */ (ext) -> {}));

    try {
      blockCommandThread.start();
      blockCommand.awaitRunning();
      blockedCommandThread.start();

      while (!outErr.errAsLatin1().contains("Another command")) {
        Thread.sleep(100);
      }
      assertThat(outErr.errAsLatin1())
          .contains(
              "Another command (blocking client) is running. Waiting for it to complete on the"
                  + " server (server_pid=42)...");
    } finally {
      blockCommand.unblock();
      // We don't care what happened on the threads, don't assert state to make sure we join both.
      blockCommandThread.join();
      blockedCommandThread.join();
    }
  }

  @Test
  public void testBlockForLockTimeoutExpires() throws Exception {
    BlockCommand blockCommand = new BlockCommand();
    runtime.overrideCommands(ImmutableList.of(blockCommand, bar));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime, /* serverPid= */ 42);

    Thread blockCommandThread =
        new TestThread(
            () ->
                dispatch.exec(ImmutableList.of("block"), "blocking client", new RecordingOutErr()));
    try {
      blockCommandThread.start();
      blockCommand.awaitRunning();

      BlazeCommandResult result =
          dispatch.exec(
              InvocationPolicy.getDefaultInstance(),
              ImmutableList.of("bar"),
              outErr,
              Duration.ofMillis(50),
              UiVerbosity.NORMAL,
              "test client",
              runtime.getClock().currentTimeMillis(),
              /* startupOptionsTaggedWithBazelRc= */ Optional.empty(),
              /* idleTaskResultsSupplier= */ () -> ImmutableList.of(),
              /* commandExtensions= */ ImmutableList.of(),
              /* commandExtensionReporter= */ (ext) -> {});

      assertThat(result.getExitCode()).isEqualTo(ExitCode.LOCK_HELD_NOBLOCK_FOR_LOCK);
      assertThat(outErr.errAsLatin1())
          .contains(
              "Another command (blocking client) is running. Exiting because --block_for_lock=50ms"
                  + " timeout expired.");
    } finally {
      blockCommand.unblock();
      blockCommandThread.join();
    }
  }

  @Test
  public void testDetectsInvalidCommandLineOptions() throws Exception {
    runtime.overrideCommands(ImmutableList.of(foo));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);
    BlazeCommandResult result = dispatch.exec(asList("foo", "--invalid"), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.COMMAND_LINE_ERROR);
    assertThat(outErr.errAsLatin1()).contains("Unrecognized option: --invalid\n");
  }

  @Test
  public void testReportsCommandNotFound() throws Exception {
    runtime.overrideCommands(ImmutableList.of(foo));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);
    BlazeCommandResult result = dispatch.exec(asList("baz"), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.COMMAND_LINE_ERROR);
    assertThat(outErr.errAsLatin1())
        .matches("Command 'baz' not found. Try '(blaze|bazel) help'.\n");
  }

  @Test
  public void testProvidesHelpWhenNoCommandSpecified() throws Exception {
    @Command(name = "help", shortDescription = "", help = "")
    class HelpCommand implements BlazeCommand {
      @Override
      public BlazeCommandResult exec(CommandEnvironment env, OptionsParsingResult options) {
        env.getReporter().getOutErr().printOutLn("This is the help message.");
        return BlazeCommandResult.success();
      }

    }
    runtime.overrideCommands(ImmutableList.of(new HelpCommand()));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);
    BlazeCommandResult result = dispatch.exec(ImmutableList.of(), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.SUCCESS);
    assertThat(outErr.outAsLatin1()).isEqualTo("This is the help message.\n");
  }

  @Test
  public void testOptionsDefaults() throws Exception {
    List<String> blazercOpts =
        ImmutableList.of(
            "--rc_source=/home/jrluser/.blazerc",
            "--default_override=0:foo=--stdout",
            "--default_override=0:foo=stdout",
            "--default_override=0:foo=--stderr",
            "--default_override=0:foo=stderr",
            "--announce_rc");

    runtime.overrideCommands(ImmutableList.of(foo));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);

    List<String> cmdLine = Lists.newArrayList("foo");
    cmdLine.addAll(blazercOpts);
    BlazeCommandResult result = dispatch.exec(cmdLine, "test", outErr);
    assertThat(outErr.outAsLatin1()).isEqualTo("stdout");
    // TODO(bazel-team): Fix inconsistent line breaks that make the regex match necessary.
    assertThat(outErr.errAsLatin1())
        .containsMatch(
            "INFO: Reading rc options for 'foo' from /home/jrluser/.blazerc:\\s+"
                + "  'foo' options: --stdout stdout --stderr stderr\\s+"
                + "stderr");
    assertThat(result.getExitCode()).isEqualTo(ExitCode.SUCCESS);

    // Explicit options override those from config file:
    result = dispatch.exec(asList("foo", "--success=false"), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.BUILD_FAILURE);
  }

  @Test
  public void testIllegalOptions() throws Exception {
    runtime.overrideCommands(ImmutableList.of(foo));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);
    BlazeCommandResult result = dispatch.exec(
        asList("foo", "--not_a_valid_option"), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.COMMAND_LINE_ERROR);
  }

  @Command(
      name = "wiz",
      inheritsOptionsFrom = {FooCommand.class},
      shortDescription = "",
      help = "")
  private static class WizCommand extends FooCommand {}

  @Test
  public void testInheritanceOfOptionDefaults() throws Exception {
    // "foo" options in ~/.blazerc should apply to "wiz" too...
    List<String> blazercOpts =
        ImmutableList.of(
            "--rc_source=/home/jrluser/.blazerc",
            "--default_override=0:foo=--stdout",
            "--default_override=0:foo=stdout",
            "--default_override=0:foo=--stderr",
            "--default_override=0:foo=stderr",
            "--announce_rc");
    runtime.overrideCommands(ImmutableList.of(foo, new WizCommand()));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);

    List<String> cmdLine = Lists.newArrayList("wiz");
    cmdLine.addAll(blazercOpts);
    dispatch.exec(cmdLine, "test", outErr);
    assertThat(outErr.outAsLatin1()).isEqualTo("stdout");
    // TODO(bazel-team): Fix inconsistent line breaks that make the regex match necessary.
    assertThat(outErr.errAsLatin1())
        .containsMatch(
            "INFO: Reading rc options for 'wiz' from /home/jrluser/.blazerc:\\s+"
                + "  Inherited 'foo' options: --stdout stdout --stderr stderr\\s+"
                + "stderr");
  }

  @Test
  public void testBinaryCommandOutput() throws Exception {
    runtime.overrideCommands(ImmutableList.of(new BinaryCommand()));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);

    final String ansiEscapedString = AnsiTestingCommand.ANSI_CODE;

    // Binary commands do not remove ANSI control codes.
    BlazeCommandResult result = dispatch.exec(
        asList("binary", "--color=no"), "test", outErr);
    String out = outErr.outAsLatin1();
    String err = outErr.errAsLatin1();

    MoreAsserts.assertExitCode(ExitCode.SUCCESS.getNumericExitCode(),
        result.getExitCode().getNumericExitCode(), out, err);
    assertThat(out).contains(ansiEscapedString);
  }

  @Test
  public void testAsciiCommandOutput() throws Exception {
    runtime.overrideCommands(ImmutableList.of(new AsciiCommand()));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);

    final String ansiEscapedString = AnsiTestingCommand.ANSI_CODE;

    // ASCII commands remove ANSI control codes.
    BlazeCommandResult result = dispatch.exec(asList("ascii", "--color=no"),
        "test", outErr);
    String out = outErr.outAsLatin1();
    String err = outErr.errAsLatin1();

    MoreAsserts.assertExitCode(ExitCode.SUCCESS.getNumericExitCode(),
        result.getExitCode().getNumericExitCode(), out, err);
    assertThat(out).doesNotContain(ansiEscapedString);
  }

  @Test
  public void testWaitingForTimestampGranularityMonitor() throws Exception {
    runtime.overrideCommands(ImmutableList.of(foo));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);

    for (int i = 0; i < 3; i++) {
      BlazeCommandResult result = dispatch.exec(Arrays.asList("foo"), "test", outErr);
      assertThat(result.getExitCode()).isEqualTo(ExitCode.SUCCESS);
    }

    assertThat(outErr.outAsLatin1()).isEmpty();
    for (String line : outErr.errAsLatin1().split("\n")) {
      assertThat(line)
          .containsMatch(
              "^|Blaze waited .* to avoid potential file system timestamp granularity issues");
    }
  }

  /**
   * Regression test for b/136003907.
   *
   * <p>Tests that even if {@link System#out} or {@link System#err} are read and retained during the
   * lifetime of a command (which we cannot prevent, since they are public), there is no memory leak
   * of {@link CommandEnvironment#getReporter}.
   */
  @Test
  public void noMemoryLeakOfReporterThroughSystemOutErr() throws Exception {
    @Command(name = "retain_out_err", shortDescription = "", help = "")
    final class SystemOutErrRetainingCommand implements BlazeCommand {
      private final PrintStream defaultStdout = System.out;
      private final PrintStream defaultStderr = System.err;
      private WeakReference<Reporter> reporterRef;

      @Override
      public BlazeCommandResult exec(CommandEnvironment env, OptionsParsingResult options) {
        PrintStream overriddenStdout = System.out;
        assertThat(overriddenStdout).isNotNull();
        assertThat(overriddenStdout).isNotEqualTo(defaultStdout);

        PrintStream overriddenStderr = System.err;
        assertThat(overriddenStderr).isNotNull();
        assertThat(overriddenStderr).isNotEqualTo(defaultStderr);

        Reporter reporter = env.getReporter();
        assertThat(reporter).isNotNull();
        reporterRef = new WeakReference<>(env.getReporter());

        return BlazeCommandResult.success();
      }
    }

    SystemOutErrRetainingCommand cmd = new SystemOutErrRetainingCommand();
    runtime.overrideCommands(ImmutableList.of(cmd));
    BlazeCommandDispatcher dispatcher = new BlazeCommandDispatcher(runtime);

    dispatcher.exec(ImmutableList.of("retain_out_err"), "test", outErr);

    GcFinalization.awaitClear(cmd.reporterRef);
  }

  @Test
  public void useHighestPriorityExitCode() throws Exception {
    DetailedExitCode arbitraryError1 =
        DetailedExitCode.of(
            FailureDetail.newBuilder()
                .setMessage("This error message should be overwritten.")
                .setCommand(
                    FailureDetails.Command.newBuilder()
                        .setCode(FailureDetails.Command.Code.COMMAND_NOT_FOUND))
                .build());
    DetailedExitCode infrastructureFailure =
        DetailedExitCode.of(
            FailureDetail.newBuilder()
                .setMessage("This is an infrastructure failure so this error should take priority.")
                .setCommand(
                    FailureDetails.Command.newBuilder()
                        .setCode(
                            FailureDetails.Command.Code
                                .STARLARK_CPU_PROFILE_FILE_INITIALIZATION_FAILURE))
                .build());
    DetailedExitCode arbitraryError2 =
        DetailedExitCode.of(
            FailureDetail.newBuilder()
                .setMessage("This error message should be overrwritten.")
                .setCommand(
                    FailureDetails.Command.newBuilder()
                        .setCode(FailureDetails.Command.Code.INVOCATION_POLICY_INVALID))
                .build());
    initializeRuntimeInternal(
        new BlazeModule() {
          @Override
          public void beforeCommand(CommandEnvironment env) throws AbruptExitException {
            throw new AbruptExitException(arbitraryError1);
          }
        },
        new BlazeModule() {
          @Override
          public void beforeCommand(CommandEnvironment env) throws AbruptExitException {
            throw new AbruptExitException(infrastructureFailure);
          }
        },
        new BlazeModule() {
          @Override
          public void beforeCommand(CommandEnvironment env) throws AbruptExitException {
            throw new AbruptExitException(arbitraryError2);
          }
        });
    runtime.overrideCommands(ImmutableList.of(foo));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);
    BlazeCommandResult result =
        dispatch.exec(Arrays.asList("foo", "--config=UNDEFINED_CONFIG_VALUE"), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.LOCAL_ENVIRONMENTAL_ERROR);
    assertThat(result.getExitCode().isInfrastructureFailure()).isTrue();
    assertThat(result.getDetailedExitCode()).isEqualTo(infrastructureFailure);
    assertThat(outErr.errAsLatin1())
        .contains("This is an infrastructure failure so this error should take priority.");
  }

  @Test
  public void useFirstExitCodeIfAllHaveEquivalentPriority() throws Exception {
    // The options parsing failure should be encountered first.
    DetailedExitCode optionsParseFailure =
        DetailedExitCode.of(
            FailureDetail.newBuilder()
                .setMessage(
                    "Error parsing options: Config value \'UNDEFINED_CONFIG_VALUE\' is not defined"
                        + " in any .rc file")
                .setCommand(
                    FailureDetails.Command.newBuilder()
                        .setCode(FailureDetails.Command.Code.OPTIONS_PARSE_FAILURE))
                .build());
    DetailedExitCode arbitraryError1 =
        DetailedExitCode.of(
            FailureDetail.newBuilder()
                .setMessage("This error message should be overrwritten.")
                .setCommand(
                    FailureDetails.Command.newBuilder()
                        // Arbitrarily chosen error code.
                        .setCode(FailureDetails.Command.Code.INVOCATION_POLICY_INVALID))
                .build());
    DetailedExitCode arbitraryError2 =
        DetailedExitCode.of(
            FailureDetail.newBuilder()
                .setMessage("This error message should be overwritten.")
                .setCommand(
                    FailureDetails.Command.newBuilder()
                        // Arbitrarily chosen error code.
                        .setCode(FailureDetails.Command.Code.COMMAND_NOT_FOUND))
                .build());
    initializeRuntimeInternal(
        new BlazeModule() {
          @Override
          public void beforeCommand(CommandEnvironment env) throws AbruptExitException {
            throw new AbruptExitException(arbitraryError1);
          }
        },
        new BlazeModule() {
          @Override
          public void beforeCommand(CommandEnvironment env) throws AbruptExitException {
            throw new AbruptExitException(arbitraryError2);
          }
        });
    runtime.overrideCommands(ImmutableList.of(foo));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);
    BlazeCommandResult result =
        dispatch.exec(Arrays.asList("foo", "--config=UNDEFINED_CONFIG_VALUE"), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.COMMAND_LINE_ERROR);
    assertThat(result.getDetailedExitCode()).isEqualTo(optionsParseFailure);
    assertThat(outErr.errAsLatin1())
        .contains("Config value 'UNDEFINED_CONFIG_VALUE' is not defined in any .rc file");
  }

  @Test
  public void tracksMostRecentInvocationId() throws Exception {
    AtomicReference<UUID> idInBeforeCommand = new AtomicReference<>();
    AtomicReference<UUID> idInCommand = new AtomicReference<>();
    AtomicReference<UUID> idInAfterCommand = new AtomicReference<>();
    AtomicReference<UUID> idInCommandComplete = new AtomicReference<>();
    initializeRuntimeInternal(
        new BlazeModule() {
          @Override
          public void beforeCommand(CommandEnvironment env) {
            idInBeforeCommand.set(runtime.getMostRecentInvocationId());
          }

          @Override
          public void afterCommand() {
            idInAfterCommand.set(runtime.getMostRecentInvocationId());
          }

          @Override
          public void commandComplete() {
            idInCommandComplete.set(runtime.getMostRecentInvocationId());
          }
        });
    @Command(name = "record_id", shortDescription = "", help = "")
    class RecordIdCommand implements BlazeCommand {
      @Override
      public BlazeCommandResult exec(CommandEnvironment env, OptionsParsingResult options) {
        idInCommand.set(runtime.getMostRecentInvocationId());
        return BlazeCommandResult.success();
      }
    }
    runtime.overrideCommands(ImmutableList.of(new RecordIdCommand()));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);

    assertThat(runtime.getMostRecentInvocationId()).isNull();

    UUID firstId = UUID.fromString("00000000-0000-0000-0000-000000000001");
    assertThat(
            dispatch
                .exec(Arrays.asList("record_id", "--invocation_id=" + firstId), "test", outErr)
                .isSuccess())
        .isTrue();
    assertThat(idInBeforeCommand.get()).isEqualTo(firstId);
    assertThat(idInCommand.get()).isEqualTo(firstId);
    assertThat(idInAfterCommand.get()).isEqualTo(firstId);
    assertThat(idInCommandComplete.get()).isEqualTo(firstId);
    assertThat(runtime.getMostRecentInvocationId()).isEqualTo(firstId);

    // An early exit during option parsing still updates the most recent invocation ID.
    UUID secondId = UUID.fromString("00000000-0000-0000-0000-000000000002");
    assertThat(
            dispatch
                .exec(
                    Arrays.asList(
                        "record_id",
                        "--invocation_id=" + secondId,
                        "--config=UNDEFINED_CONFIG_VALUE"),
                    "test",
                    outErr)
                .isSuccess())
        .isFalse();
    assertThat(idInBeforeCommand.get()).isEqualTo(secondId);
    assertThat(runtime.getMostRecentInvocationId()).isEqualTo(secondId);
  }

  private static final DetailedExitCode BEFORE_COMMAND_FAILURE =
      DetailedExitCode.of(
          FailureDetail.newBuilder()
              .setMessage("beforeCommandError")
              .setCommand(
                  FailureDetails.Command.newBuilder()
                      // Arbitrarily chosen error code.
                      .setCode(FailureDetails.Command.Code.INVOCATION_POLICY_INVALID))
              .build());

  private static final IdleTask IDLE_TASK =
      new IdleTask() {
        @Override
        public String displayName() {
          return "idle task";
        }

        @Override
        public void run() {}
      };

  /** Adds {@link #IDLE_TASK} to every command. */
  private static class IdleTaskModule extends BlazeModule {
    @Override
    public void beforeCommand(CommandEnvironment env) throws AbruptExitException {
      env.addIdleTask(IDLE_TASK);
    }
  }

  @Test
  public void idleTasks_keptIfAModuleAbortsTheCommand() throws Exception {
    initializeRuntimeInternal(
        new IdleTaskModule() {
          @Override
          public void beforeCommand(CommandEnvironment env) throws AbruptExitException {
            super.beforeCommand(env);
            throw new AbruptExitException(BEFORE_COMMAND_FAILURE);
          }
        });
    runtime.overrideCommands(ImmutableList.of(foo));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);
    BlazeCommandResult result = dispatch.exec(ImmutableList.of("foo"), "test", outErr);
    assertThat(result.getDetailedExitCode()).isEqualTo(BEFORE_COMMAND_FAILURE);
    assertThat(result.getIdleTasks()).containsExactly(IDLE_TASK);
  }

  @Test
  public void idleTasks_keptIfTheCommandFailsOnceTheModulesAreSetUp() throws Exception {
    initializeRuntimeInternal(
        new IdleTaskModule() {
          @Override
          public void beforeCommand(CommandEnvironment env) throws AbruptExitException {
            super.beforeCommand(env);
            env.getBlazeModuleEnvironment().exit(new AbruptExitException(BEFORE_COMMAND_FAILURE));
          }
        });
    runtime.overrideCommands(ImmutableList.of(foo));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);
    BlazeCommandResult result = dispatch.exec(ImmutableList.of("foo"), "test", outErr);
    assertThat(result.getDetailedExitCode()).isEqualTo(BEFORE_COMMAND_FAILURE);
    assertThat(result.getIdleTasks()).containsExactly(IDLE_TASK);
  }

  /** Rejects a value once the options are parsed with the main repo mapping. */
  public static class InvalidWithMappingConverter implements Converter<String> {
    @Override
    public String convert(String input, @Nullable Object conversionContext)
        throws OptionsParsingException {
      if (input.equals("invalid") && conversionContext != null) {
        throw new OptionsParsingException("invalid with the main repo mapping");
      }
      return input;
    }

    @Override
    public String getTypeDescription() {
      return "a string";
    }
  }

  @OptionsClass
  public abstract static class MainRepoMappingOptions extends OptionsBase {
    @Option(
        name = "value",
        converter = InvalidWithMappingConverter.class,
        documentationCategory = OptionDocumentationCategory.UNCATEGORIZED,
        effectTags = {OptionEffectTag.NO_OP},
        defaultValue = "")
    public abstract String getValue();
  }

  @Command(
      name = "mapping",
      options = {
        BuildLanguageOptions.class,
        CoreOptions.class,
        MainRepoMappingOptions.class,
        PackageOptions.class
      },
      shortDescription = "",
      help = "")
  private static class MainRepoMappingCommand implements BlazeCommand {
    @Override
    public boolean needsMainRepoMapping(CommandEnvironment env, OptionsParsingResult options) {
      return true;
    }

    @Override
    public BlazeCommandResult exec(CommandEnvironment env, OptionsParsingResult options) {
      throw new AssertionError("should have failed earlier");
    }
  }

  private static class MainRepoMappingModule extends IdleTaskModule {
    @Override
    public ImmutableList<PrecomputedValue.Injected> getPrecomputedValues() {
      // Package loading needs it.
      return ImmutableList.of(
          PrecomputedValue.injected(RepositoryDirectoryValue.VENDOR_DIRECTORY, Optional.empty()));
    }
  }

  /**
   * Interrupts package loading. If only the thread was interrupted, it would depend on timing
   * whether package loading notices, since it evaluates Skyframe keys uninterruptibly.
   */
  private static class InterruptedDiffAwareness implements DiffAwareness {
    @Override
    public View getCurrentView(OptionsProvider options) {
      return new View() {};
    }

    @Override
    public ModifiedFileSet getDiff(@Nullable View oldView, View newView)
        throws InterruptedException {
      throw new InterruptedException();
    }

    @Override
    public String name() {
      return "interrupted";
    }

    @Override
    public void close() {}
  }

  private void assertInterruptedCommandKeepsItsIdleTasks(
      boolean interruptPackageLoading, String message) throws Exception {
    initializeRuntimeInternal(
        new MainRepoMappingModule() {
          @Override
          public void workspaceInit(
              BlazeRuntime runtime, BlazeDirectories directories, WorkspaceBuilder builder) {
            if (interruptPackageLoading) {
              builder.addDiffAwarenessFactory(
                  (pathEntry, ignoredPaths, options) -> new InterruptedDiffAwareness());
            }
          }

          @Override
          public void beforeCommand(CommandEnvironment env) throws AbruptExitException {
            super.beforeCommand(env);
            env.getEventBus()
                .register(
                    new Object() {
                      @Subscribe
                      public void interrupt(MainRepoMappingComputationStartingEvent event) {
                        Thread.currentThread().interrupt();
                      }
                    });
          }
        });
    runtime.overrideCommands(ImmutableList.of(new MainRepoMappingCommand()));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);
    BlazeCommandResult result = dispatch.exec(ImmutableList.of("mapping"), "test", outErr);
    assertThat(Thread.interrupted()).isTrue();
    assertThat(result.getExitCode()).isEqualTo(ExitCode.INTERRUPTED);
    assertThat(outErr.errAsLatin1()).contains(message);
    assertThat(result.getIdleTasks()).contains(IDLE_TASK);
  }

  @Test
  public void idleTasks_keptIfPackageLoadingIsInterrupted() throws Exception {
    assertInterruptedCommandKeepsItsIdleTasks(
        /* interruptPackageLoading= */ true, "command interrupted while syncing package loading");
  }

  @Test
  public void idleTasks_keptIfTheMainRepoMappingIsInterrupted() throws Exception {
    assertInterruptedCommandKeepsItsIdleTasks(
        /* interruptPackageLoading= */ false,
        "command interrupted while computing main repo mapping");
  }

  @Test
  public void idleTasks_keptIfTheOptionsAreInvalidWithTheMainRepoMapping() throws Exception {
    initializeRuntimeInternal(new MainRepoMappingModule());
    runtime.overrideCommands(ImmutableList.of(new MainRepoMappingCommand()));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);
    BlazeCommandResult result =
        dispatch.exec(ImmutableList.of("mapping", "--value=invalid"), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.COMMAND_LINE_ERROR);
    assertThat(outErr.errAsLatin1()).contains("invalid with the main repo mapping");
    assertThat(result.getIdleTasks()).contains(IDLE_TASK);
  }

  @Test
  public void idleTasks_droppedIfTheOptionsAreInvalid() throws Exception {
    // The modules got only a part of the options, so a task may do what another option forbids.
    initializeRuntimeInternal(new IdleTaskModule());
    runtime.overrideCommands(ImmutableList.of(foo));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);
    BlazeCommandResult result = dispatch.exec(ImmutableList.of("foo", "--invalid"), "test", outErr);
    assertThat(result.getExitCode()).isEqualTo(ExitCode.COMMAND_LINE_ERROR);
    assertThat(result.getIdleTasks()).isEmpty();
  }

  @Command(
      name = "testcommand",
      shortDescription = "",
      help = "")
  private static class CommandCompleteRecordingCommand implements BlazeCommand {

    private final SettableFuture<CommandCompleteEvent> commandCompleteEvent =
        SettableFuture.create();
    private final Supplier<BlazeCommandResult> resultSupplier;

    private CommandCompleteRecordingCommand(Supplier<BlazeCommandResult> resultSupplier) {
      this.resultSupplier = resultSupplier;
    }

    @Subscribe
    public void onCommandComplete(CommandCompleteEvent commandComplete) {
      commandCompleteEvent.set(commandComplete);
    }

    @Override
    public BlazeCommandResult exec(CommandEnvironment env, OptionsParsingResult options) {
      env.getEventBus().register(this);
      return resultSupplier.get();
    }
  }

  @Test
  public void profilerSetsProfileOnCommandEnvironmentAndBuildSummaryStatsModule() throws Exception {
    BuildSummaryStatsModule buildSummaryStatsModule = new BuildSummaryStatsModule();
    AtomicReference<InstrumentationOutput> observedProfile = new AtomicReference<>();
    initializeRuntimeInternal(
        buildSummaryStatsModule,
        new BlazeModule() {
          @Override
          public void beforeCommand(CommandEnvironment env) {
            observedProfile.set(env.getProfile());
          }
        });
    BuildResult buildResult = new BuildResult(/* startTimeMillis= */ 1000L);
    buildResult.setStopTime(2000L);
    AtomicReference<BuildResult> currentBuildResult = new AtomicReference<>(buildResult);
    @Command(name = "profiletest", shortDescription = "", help = "")
    final class ProfileTestCommand implements BlazeCommand {
      @Override
      public BlazeCommandResult exec(CommandEnvironment env, OptionsParsingResult options) {
        buildSummaryStatsModule.buildComplete(currentBuildResult.get());
        return BlazeCommandResult.success();
      }
    }
    runtime.overrideCommands(ImmutableList.of(new ProfileTestCommand()));
    BlazeCommandDispatcher dispatch = new BlazeCommandDispatcher(runtime);

    BlazeCommandResult result =
        dispatch.exec(
            asList("profiletest", "--experimental_generate_json_trace_profile"), "test", outErr);

    assertThat(result.getExitCode()).isEqualTo(ExitCode.SUCCESS);
    assertThat(observedProfile.get()).isNotNull();
    assertThat(
            buildResult.getBuildToolLogCollection().getLocalFiles().stream()
                .map(LogFileEntry::name)
                .toList())
        .contains("command.profile.gz");
    assertThat(scratch.dir("output_base").getChild("command.profile.gz").isSymbolicLink()).isTrue();

    BuildResult secondBuildResult = new BuildResult(/* startTimeMillis= */ 1000L);
    secondBuildResult.setStopTime(2000L);
    currentBuildResult.set(secondBuildResult);

    BlazeCommandResult secondResult =
        dispatch.exec(
            asList("profiletest", "--noexperimental_generate_json_trace_profile"), "test", outErr);

    assertThat(secondResult.getExitCode()).isEqualTo(ExitCode.SUCCESS);
    assertThat(observedProfile.get()).isNull();
    assertThat(secondBuildResult.getBuildToolLogCollection().getLocalFiles()).isEmpty();
  }
}
