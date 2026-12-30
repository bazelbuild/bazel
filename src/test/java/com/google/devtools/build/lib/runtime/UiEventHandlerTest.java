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

import static com.google.common.collect.ImmutableSet.toImmutableSet;
import static com.google.common.truth.Truth.assertThat;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.mockito.Mockito.mock;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Iterables;
import com.google.common.collect.Sets;
import com.google.common.eventbus.EventBus;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.ArtifactRoot.RootType;
import com.google.devtools.build.lib.actions.RunningActionEvent;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil.NullAction;
import com.google.devtools.build.lib.analysis.AnalysisPhaseCompleteEvent;
import com.google.devtools.build.lib.buildtool.BuildRequest;
import com.google.devtools.build.lib.buildtool.BuildResult;
import com.google.devtools.build.lib.buildtool.buildevent.BuildCompleteEvent;
import com.google.devtools.build.lib.buildtool.buildevent.BuildStartingEvent;
import com.google.devtools.build.lib.buildtool.buildevent.MainRepoMappingComputationStartingEvent;
import com.google.devtools.build.lib.cmdline.RepositoryMapping;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.events.EventKind;
import com.google.devtools.build.lib.events.ExtendedEventHandler.FetchProgress;
import com.google.devtools.build.lib.pkgcache.LoadingPhaseCompleteEvent;
import com.google.devtools.build.lib.runtime.UiOptions.UseCurses;
import com.google.devtools.build.lib.server.TerminalSizeMonitor;
import com.google.devtools.build.lib.testutil.ManualClock;
import com.google.devtools.build.lib.util.DetailedExitCode;
import com.google.devtools.build.lib.util.io.OutErr;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.common.options.Options;
import com.google.testing.junit.testparameterinjector.TestParameter;
import com.google.testing.junit.testparameterinjector.TestParameterInjector;
import java.io.IOException;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import net.starlark.java.syntax.Location;
import org.junit.Before;
import org.junit.Test;
import org.junit.experimental.runners.Enclosed;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for {@link UiEventHandler}. */
@RunWith(Enclosed.class)
public class UiEventHandlerTest {

  private static final BuildCompleteEvent BUILD_COMPLETE_EVENT =
      new BuildCompleteEvent(new BuildResult(/* startTimeMillis= */ 0));
  private static final String BUILD_DID_NOT_COMPLETE_MESSAGE =
      "\033[31m\033[1mERROR: \033[0mBuild did NOT complete successfully" + System.lineSeparator();

  /** The escape sequence that clears the progress bar when curses is enabled. */
  private static final String CLEAR_PROGRESS_BAR = "\033[1A\033[K";

  private static final ArtifactRoot OUTPUT_ROOT =
      ArtifactRoot.asDerivedRoot(
          new InMemoryFileSystem(DigestHashFunction.SHA256).getPath("/base/exec"),
          RootType.OUTPUT,
          "out");

  @TestParameter private boolean skymeldMode;

  final UiOptions uiOptions = createUiOptions();
  final FlushCollectingOutputStream output = new FlushCollectingOutputStream();
  final ManualClock clock = new ManualClock();

  UiEventHandler uiEventHandler;

  UiOptions createUiOptions() {
    UiOptions options = Options.getDefaults(UiOptions.class);
    options.setShowProgress(false);
    options.setEventKindFilters(ImmutableList.of());
    return options;
  }

  void createUiEventHandler(EventKind outputKind) {
    createUiEventHandler(outputKind, TerminalSizeMonitor.NOOP);
  }

  void createUiEventHandler(EventKind outputKind, TerminalSizeMonitor terminalSizeMonitor) {
    output.flush();
    output.flushed.clear();

    OutErr outErr =
        switch (outputKind) {
          case STDOUT -> OutErr.create(/* out= */ output, /* err= */ mock(OutputStream.class));
          case STDERR -> OutErr.create(/* out= */ mock(OutputStream.class), /* err= */ output);
          default -> throw new AssertionError(outputKind);
        };

    uiEventHandler =
        new UiEventHandler(
            outErr,
            uiOptions,
            /* quiet= */ false,
            clock,
            new EventBus(),
            /* workspacePathFragment= */ null,
            skymeldMode,
            terminalSizeMonitor);
    uiEventHandler.mainRepoMappingComputationStarted(new MainRepoMappingComputationStartingEvent());
    uiEventHandler.buildStarted(
        BuildStartingEvent.create(
            "outputFileSystemType",
            /* usesInMemoryFileSystem= */ false,
            mock(BuildRequest.class),
            /* workspace= */ null,
            "/pwd"));
  }

  private static Event.ProcessOutput processOutput(String stdout, String stderr) {
    return new Event.ProcessOutput() {
      @Override
      public String getStdOutPath() {
        return "stdout.log";
      }

      @Override
      public long getStdOutSize() {
        return stdout.length();
      }

      @Override
      public byte[] getStdOut() {
        return stdout.getBytes(UTF_8);
      }

      @Override
      public String getStdErrPath() {
        return "stderr.log";
      }

      @Override
      public long getStdErrSize() {
        return stderr.length();
      }

      @Override
      public byte[] getStdErr() {
        return stderr.getBytes(UTF_8);
      }
    };
  }

  /** Test cases that exercise both stdout and stderr. */
  @RunWith(TestParameterInjector.class)
  public static final class StdoutAndStderrTest extends UiEventHandlerTest {

    @TestParameter({"STDOUT", "STDERR"})
    private EventKind outputKind;

    @Before
    public void createUiEventHandler() {
      createUiEventHandler(outputKind);
    }

    @Test
    public void buildComplete_outputsBuildFailedOnStderr() {
      uiEventHandler.buildComplete(BUILD_COMPLETE_EVENT);

      if (outputKind == EventKind.STDOUT) {
        output.assertFlushed();
      } else {
        output.assertFlushed(BUILD_DID_NOT_COMPLETE_MESSAGE);
      }
    }

    @Test
    public void buildComplete_flushesBufferedMessage() {
      uiEventHandler.handle(output("hello"));
      uiEventHandler.buildComplete(BUILD_COMPLETE_EVENT);

      if (outputKind == EventKind.STDOUT) {
        output.assertFlushed("hello");
      } else {
        output.assertFlushed("hello", System.lineSeparator() + BUILD_DID_NOT_COMPLETE_MESSAGE);
      }
    }

    @Test
    public void buildComplete_successfulBuild() {
      uiEventHandler.handle(output(""));
      var buildSuccessResult = new BuildResult(/* startTimeMillis= */ 0);
      buildSuccessResult.setDetailedExitCode(DetailedExitCode.success());
      uiEventHandler.buildComplete(new BuildCompleteEvent(buildSuccessResult));

      if (outputKind == EventKind.STDOUT) {
        output.assertFlushed();
      } else {
        output.assertFlushed(
            "\033[32mINFO: \033[0mBuild completed successfully, 0 total actions"
                + System.lineSeparator());
      }
    }

    @Test
    public void buildComplete_emptyBuffer_outputsBuildFailedOnStderr() {
      uiEventHandler.handle(output(""));
      uiEventHandler.buildComplete(BUILD_COMPLETE_EVENT);

      if (outputKind == EventKind.STDOUT) {
        output.assertFlushed();
      } else {
        output.assertFlushed(BUILD_DID_NOT_COMPLETE_MESSAGE);
      }
    }

    @Test
    public void handleOutputEvent_buffersWithoutNewline() {
      uiEventHandler.handle(output("hello"));
      output.assertFlushed();
    }

    @Test
    public void handleOutputEvent_concatenatesInBuffer() {
      uiEventHandler.handle(output("hello "));
      uiEventHandler.handle(output("there"));
      uiEventHandler.buildComplete(BUILD_COMPLETE_EVENT);

      if (outputKind == EventKind.STDOUT) {
        output.assertFlushed("hello there");
      } else {
        output.assertFlushed(
            "hello there", System.lineSeparator() + BUILD_DID_NOT_COMPLETE_MESSAGE);
      }
    }

    @Test
    public void handleOutputEvent_flushesOnNewline() {
      uiEventHandler.handle(output("hello\n"));
      output.assertFlushed("hello\n");
    }

    @Test
    public void handleOutputEvent_flushesOnlyUntilNewline() {
      uiEventHandler.handle(output("hello\nworld"));
      output.assertFlushed("hello\n");
    }

    @Test
    public void handleOutputEvent_flushesUntilLastNewline() {
      uiEventHandler.handle(output("hello\nto\neveryone"));
      output.assertFlushed("hello\nto\n");
    }

    @Test
    public void handleOutputEvent_flushesMultiLineMessageAtOnce() {
      uiEventHandler.handle(output("hello\neveryone\n"));
      output.assertFlushed("hello\neveryone\n");
    }

    @Test
    public void handleOutputEvent_concatenatesBufferBeforeFlushingOnNewline() {
      uiEventHandler.handle(output("hello"));
      uiEventHandler.handle(output(" there!\nmore text"));

      output.assertFlushed("hello there!\n");
    }

    @Test
    public void handleActionExecutionError_outputsErrorHeaderThenSubprocessStderr() {
      Event errorEvent =
          Event.error(
              Location.fromFileLineColumn("pkg/foo/BUILD.bazel", 10, 5),
              "Action failed: command failed");
      uiEventHandler.handle(
          errorEvent.withProcessOutput(processOutput("", "compiler error: syntax error\n")));

      if (outputKind == EventKind.STDERR) {
        output.assertFlushed(
            "\033[31m\033[1mERROR: \033[0mpkg/foo/BUILD.bazel:10:5: Action failed: command"
                + " failed"
                + System.lineSeparator(),
            "compiler error: syntax error\n");
      }
    }

    // This test only exercises progress bar code when testing stderr output, since we don't make
    // any assertions on stderr (where the progress bar is written) when testing stdout.
    @Test
    public void noChangeOnUnflushedWrite() {
      uiOptions.setShowProgress(true);
      uiOptions.setUseCursesEnum(UseCurses.YES);
      createUiEventHandler();
      if (outputKind == EventKind.STDERR) {
        assertThat(output.flushed).hasSize(2);
        output.flushed.clear();
      }
      // Unterminated strings are saved in memory and not pushed out at all.
      assertThat(output.flushed).isEmpty();
      assertThat(output.writtenSinceFlush).isEmpty();
    }

    /** A kind that {@code --ui_event_filters} hides, and the prefix of its events on stderr. */
    private enum FilteredKind {
      INFO("-info", "\033[32mINFO: \033[0m"),
      ERROR("-error", "\033[31m\033[1mERROR: \033[0m");

      private final String filter;
      private final String prefix;

      FilteredKind(String filter, String prefix) {
        this.filter = filter;
        this.prefix = prefix;
      }

      Event event(String message) {
        return Event.of(EventKind.valueOf(name()), message);
      }
    }

    @Test
    public void filteredKind_hidesActionOutput(@TestParameter FilteredKind kind) throws Exception {
      uiOptions.setEventKindFilters(
          ImmutableList.of(new UiOptions.EventFiltersConverter().convert(kind.filter)));
      createUiEventHandler();

      uiEventHandler.handle(
          kind.event("Compiling a.cc")
              .withProcessOutput(processOutput("on stdout\n", "on stderr\n")));

      output.assertFlushed();
    }

    @Test
    public void filteredKind_keepActionOutput_hidesOnlyEventsWithoutOutput(
        @TestParameter FilteredKind kind) throws Exception {
      uiOptions.setEventKindFilters(
          ImmutableList.of(new UiOptions.EventFiltersConverter().convert(kind.filter)));
      uiOptions.setKeepActionOutput(true);
      createUiEventHandler();

      uiEventHandler.handle(kind.event("without output"));
      uiEventHandler.handle(
          kind.event("Compiling a.cc")
              .withProcessOutput(processOutput("on stdout\n", "on stderr\n")));

      if (outputKind == EventKind.STDOUT) {
        output.assertFlushed("on stdout\n");
      } else {
        output.assertFlushed(
            kind.prefix + "Compiling a.cc" + System.lineSeparator(), "on stderr\n");
      }
    }

    private Event output(String message) {
      return Event.of(outputKind, message);
    }
  }

  /** Test cases that only exercise stdout. */
  @RunWith(JUnit4.class)
  public static final class StdoutOnlyTest extends UiEventHandlerTest {

    @Before
    public void createUiEventHandler() {
      createUiEventHandler(EventKind.STDOUT);
    }

    @Test
    public void handleOutputEvent_flushesRemainingLines() {
      uiEventHandler.handle(Event.of(EventKind.STDOUT, "hello\nto\neveryone"));
      output.assertFlushed("hello\nto\n");
      uiEventHandler.afterCommand(new AfterCommandEvent());
      output.assertFlushed("hello\nto\n", "everyone");
    }
  }

  /** Test cases that only exercise stderr. */
  @RunWith(JUnit4.class)
  public static final class StderrOnlyTest extends UiEventHandlerTest {

    @Before
    public void createUiEventHandler() {
      createUiEventHandler(EventKind.STDERR);
    }

    @Test
    public void buildCompleteMessageDoesntOverrideError() {
      uiOptions.setShowProgress(true);
      uiOptions.setUseCursesEnum(UseCurses.YES);
      createUiEventHandler();

      uiEventHandler.buildComplete(BUILD_COMPLETE_EVENT);
      uiEventHandler.handle(Event.error("Show me this!"));
      uiEventHandler.afterCommand(new AfterCommandEvent());

      assertThat(output.flushed).hasSize(5);
      assertThat(output.flushed.get(3)).contains("Show me this!");
      assertThat(output.flushed.get(4)).doesNotContain(CLEAR_PROGRESS_BAR);
    }

    @Test
    public void afterCommand_fetchNeverFinished_stopsUpdateThread() {
      ImmutableSet<Thread> threadsBefore = liveUpdateThreads();
      createUiEventHandler();
      Thread updateThread =
          Iterables.getOnlyElement(Sets.difference(liveUpdateThreads(), threadsBefore));

      uiEventHandler.downloadProgress(
          new FetchProgress() {
            @Override
            public String getResourceIdentifier() {
              return "repository @@foo";
            }

            @Override
            public String getProgress() {
              return "starting";
            }

            @Override
            public boolean isFinished() {
              return false;
            }
          });
      uiEventHandler.buildComplete(BUILD_COMPLETE_EVENT);
      assertThat(updateThread.isAlive()).isTrue();

      uiEventHandler.afterCommand(new AfterCommandEvent());
      assertThat(updateThread.isAlive()).isFalse();
    }

    @Test
    public void temporarilyDisableProgress() throws Exception {
      uiOptions.setShowProgress(true);
      uiOptions.setUseCursesEnum(UseCurses.YES);
      uiOptions.setShowProgressRateLimit(1);
      uiOptions.setUiActionsShown(2);
      createUiEventHandler();
      NullAction action1 = actionWithProgressMessage("Executing action 1", "action1.out");
      NullAction action2 = actionWithProgressMessage("Executing action 2", "action2.out");
      uiEventHandler.loadingComplete(
          new LoadingPhaseCompleteEvent(
              ImmutableSet.of(), ImmutableSet.of(), RepositoryMapping.EMPTY));
      uiEventHandler.analysisComplete(mock(AnalysisPhaseCompleteEvent.class));
      output.flushed.clear();

      // Showing progress, running actions shown.
      clock.advanceMillis(2000);
      uiEventHandler.runningAction(new RunningActionEvent(action1, "local"));
      assertThat(output.flushed).hasSize(1);
      assertThat(output.flushed.getFirst()).contains("Executing action 1;");

      // Disable progress, progress bar cleared.
      assertThat(uiEventHandler.disableProgress()).isTrue();
      assertThat(output.flushed).hasSize(2);
      assertThat(output.flushed.getLast()).endsWith(CLEAR_PROGRESS_BAR);

      // Another action starts running, still no progress updates.
      clock.advanceMillis(2000);
      uiEventHandler.runningAction(new RunningActionEvent(action2, "local"));
      assertThat(output.flushed).hasSize(2);

      // Enable progress again, progress bar written with both running actions.
      uiEventHandler.enableProgress();
      assertThat(output.flushed).hasSize(3);
      assertThat(output.flushed.getLast()).contains("2 actions running");
      assertThat(output.flushed.getLast()).contains("Executing action 1;");
      assertThat(output.flushed.getLast()).contains("Executing action 2;");
    }

    @Test
    public void terminalSizeChangeRefreshesProgressBarWithNewWidth() {
      TerminalSizeMonitor terminalSizeMonitor = new TerminalSizeMonitor();
      uiOptions.setShowProgress(true);
      uiOptions.setUseCursesEnum(UseCurses.YES);
      createUiEventHandler(EventKind.STDERR, terminalSizeMonitor);
      uiEventHandler.mainRepoMappingComputationStarted(
          new MainRepoMappingComputationStartingEvent());
      output.flushed.clear();

      terminalSizeMonitor.updateTerminalSize(/* columns= */ 12, /* rows= */ 24);
      assertThat(output.flushed.getLast()).contains(CLEAR_PROGRESS_BAR);
      output.flushed.clear();

      terminalSizeMonitor.updateTerminalSize(/* columns= */ 80, /* rows= */ 24);
      assertThat(countOccurrences(output.flushed.getLast(), CLEAR_PROGRESS_BAR)).isAtLeast(2);
    }

    @Test
    public void progressOff_disableProgressReturnsFalse() throws Exception {
      uiOptions.setShowProgress(false);
      createUiEventHandler();
      assertThat(uiEventHandler.disableProgress()).isFalse();
    }

    @Test
    public void progressAlreadyDisabled_disableProgressReturnsFalse() throws Exception {
      uiOptions.setShowProgress(true);
      createUiEventHandler();
      assertThat(uiEventHandler.disableProgress()).isTrue();
      assertThat(uiEventHandler.disableProgress()).isFalse();
    }

    private static NullAction actionWithProgressMessage(String progressMessage, String outputPath) {
      Artifact output = ActionsTestUtil.createArtifact(OUTPUT_ROOT, outputPath);
      return new NullAction(output) {
        @Override
        protected String getRawProgressMessage() {
          return progressMessage;
        }
      };
    }
  }

  private static ImmutableSet<Thread> liveUpdateThreads() {
    return Thread.getAllStackTraces().keySet().stream()
        .filter(thread -> thread.getName().equals("cli-update-thread"))
        .collect(toImmutableSet());
  }

  private static int countOccurrences(String haystack, String needle) {
    int count = 0;
    int index = 0;
    while ((index = haystack.indexOf(needle, index)) != -1) {
      count++;
      index += needle.length();
    }
    return count;
  }

  private static final class FlushCollectingOutputStream extends OutputStream {
    private final List<String> flushed = new ArrayList<>();
    private String writtenSinceFlush = "";

    @Override
    public void write(int b) throws IOException {
      write(new byte[] {(byte) b});
    }

    @Override
    public void write(byte[] bytes, int offset, int len) {
      writtenSinceFlush += new String(Arrays.copyOfRange(bytes, offset, offset + len), UTF_8);
    }

    @Override
    public void flush() {
      // Ignore inconsequential extra flushes.
      if (!writtenSinceFlush.isEmpty()) {
        flushed.add(writtenSinceFlush);
      }
      writtenSinceFlush = "";
    }

    private void assertFlushed(String... messages) {
      assertThat(writtenSinceFlush).isEmpty();
      assertThat(flushed).containsExactlyElementsIn(messages);
    }
  }
}
