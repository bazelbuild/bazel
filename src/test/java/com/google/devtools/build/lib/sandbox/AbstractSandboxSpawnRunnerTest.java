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

package com.google.devtools.build.lib.sandbox;

import static com.google.common.truth.Truth.assertThat;
import static com.google.common.util.concurrent.Futures.immediateVoidFuture;
import static org.junit.Assert.assertThrows;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.io.ByteStreams;
import com.google.common.util.concurrent.ListenableFuture;
import com.google.devtools.build.lib.actions.ActionContext;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.ResourceManager;
import com.google.devtools.build.lib.actions.ResourceSet;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.SpawnResult;
import com.google.devtools.build.lib.events.Reporter;
import com.google.devtools.build.lib.exec.ExecutionOptions;
import com.google.devtools.build.lib.exec.Protos.Digest;
import com.google.devtools.build.lib.exec.SpawnRunner.ProgressStatus;
import com.google.devtools.build.lib.exec.SpawnRunner.SpawnExecutionContext;
import com.google.devtools.build.lib.exec.local.LocalExecutionOptions;
import com.google.devtools.build.lib.exec.util.SpawnBuilder;
import com.google.devtools.build.lib.runtime.BlazeRuntime;
import com.google.devtools.build.lib.runtime.BlazeWorkspace;
import com.google.devtools.build.lib.runtime.CommandEnvironment;
import com.google.devtools.build.lib.shell.JavaSubprocessFactory;
import com.google.devtools.build.lib.shell.Subprocess;
import com.google.devtools.build.lib.shell.SubprocessBuilder;
import com.google.devtools.build.lib.testutil.TestUtils;
import com.google.devtools.build.lib.util.io.FileOutErr;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.common.options.OptionsParser;
import java.io.ByteArrayInputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.SortedMap;
import java.util.TreeMap;
import javax.annotation.Nullable;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Unit tests for {@link AbstractSandboxSpawnRunner} output-locking lifecycle. */
@RunWith(JUnit4.class)
public final class AbstractSandboxSpawnRunnerTest {
  private Path execRoot;
  private FileOutErr fileOutErr;
  private CommandEnvironment cmdEnv;

  @Before
  public void setUp() throws Exception {
    FileSystem fileSystem = new InMemoryFileSystem(DigestHashFunction.SHA256);
    Path testRoot = fileSystem.getPath(TestUtils.tmpDir());
    execRoot = testRoot.getRelative("execroot");
    execRoot.createDirectoryAndParents();
    fileOutErr = new FileOutErr(testRoot.getChild("stdout"), testRoot.getChild("stderr"));

    OptionsParser optionsParser =
        OptionsParser.builder()
            .optionsClasses(
                SandboxOptions.class, LocalExecutionOptions.class, ExecutionOptions.class)
            .build();
    BlazeRuntime runtime = mock(BlazeRuntime.class);
    when(runtime.getFileSystem()).thenReturn(fileSystem);
    BlazeWorkspace workspace = mock(BlazeWorkspace.class);
    ResourceManager resourceManager = new ResourceManager();
    resourceManager.setAvailableResources(ResourceSet.create(100, 1, 1));

    cmdEnv = mock(CommandEnvironment.class);
    when(cmdEnv.getOptions()).thenReturn(optionsParser);
    when(cmdEnv.getRuntime()).thenReturn(runtime);
    when(cmdEnv.getBlazeWorkspace()).thenReturn(workspace);
    when(cmdEnv.getExecRoot()).thenReturn(execRoot);
    when(cmdEnv.getLocalResourceManager()).thenReturn(resourceManager);
    when(cmdEnv.getReporter()).thenReturn(new Reporter());
    when(cmdEnv.getClientEnv()).thenReturn(ImmutableMap.of());
  }

  @After
  public void tearDown() {
    SubprocessBuilder.setDefaultSubprocessFactory(JavaSubprocessFactory.INSTANCE);
  }

  @Test
  public void writesOutputsInPlaceTrue_locksOutputsOnceBeforeSetupAndExecution() throws Exception {
    List<String> events = new ArrayList<>();
    installRecordingSubprocessFactory(events);
    AbstractSandboxSpawnRunner runner =
        createRunner(/* writesOutputsInPlace= */ true, events);
    Spawn spawn = new SpawnBuilder("tool.exe").build();
    RecordingSpawnExecutionContext context =
        new RecordingSpawnExecutionContext(fileOutErr, events, /* interruptOnLock= */ false);

    SpawnResult result = runner.exec(spawn, context);

    assertThat(result.status()).isEqualTo(SpawnResult.Status.SUCCESS);
    assertThat(events)
        .containsExactly(
            "lockOutputFiles",
            "createFileSystem",
            "subprocessStart",
            "copyOutputs",
            "delete")
        .inOrder();
  }

  @Test
  public void writesOutputsInPlaceFalse_locksOutputsAfterExecutionBeforeCopyOutputs()
      throws Exception {
    List<String> events = new ArrayList<>();
    installRecordingSubprocessFactory(events);
    AbstractSandboxSpawnRunner runner =
        createRunner(/* writesOutputsInPlace= */ false, events);
    Spawn spawn = new SpawnBuilder("tool.exe").build();
    RecordingSpawnExecutionContext context =
        new RecordingSpawnExecutionContext(fileOutErr, events, /* interruptOnLock= */ false);

    SpawnResult result = runner.exec(spawn, context);

    assertThat(result.status()).isEqualTo(SpawnResult.Status.SUCCESS);
    assertThat(events)
        .containsExactly(
            "createFileSystem",
            "subprocessStart",
            "lockOutputFiles",
            "copyOutputs",
            "delete")
        .inOrder();
  }

  @Test
  public void writesOutputsInPlaceTrue_deletesSandboxWithoutStartingSubprocessWhenInterrupted() {
    List<String> events = new ArrayList<>();
    installRecordingSubprocessFactory(events);
    AbstractSandboxSpawnRunner runner =
        createRunner(/* writesOutputsInPlace= */ true, events);
    Spawn spawn = new SpawnBuilder("tool.exe").build();
    RecordingSpawnExecutionContext context =
        new RecordingSpawnExecutionContext(fileOutErr, events, /* interruptOnLock= */ true);

    assertThrows(InterruptedException.class, () -> runner.exec(spawn, context));
    assertThat(events).containsExactly("lockOutputFiles", "delete").inOrder();
  }

  private void installRecordingSubprocessFactory(List<String> events) {
    SubprocessBuilder.setDefaultSubprocessFactory(
        params -> {
          events.add("subprocessStart");
          return new FinishedSubprocess();
        });
  }

  private AbstractSandboxSpawnRunner createRunner(
      boolean writesOutputsInPlace, List<String> events) {
    return new AbstractSandboxSpawnRunner(cmdEnv) {
      @Override
      public String getName() {
        return "test-sandbox";
      }

      @Override
      protected SandboxedSpawn prepareSpawn(Spawn spawn, SpawnExecutionContext context) {
        return new RecordingSandboxedSpawn(execRoot, writesOutputsInPlace, events);
      }
    };
  }

  private static final class RecordingSandboxedSpawn implements SandboxedSpawn {
    private final Path execRoot;
    private final boolean writesOutputsInPlace;
    private final List<String> events;

    RecordingSandboxedSpawn(Path execRoot, boolean writesOutputsInPlace, List<String> events) {
      this.execRoot = execRoot;
      this.writesOutputsInPlace = writesOutputsInPlace;
      this.events = events;
    }

    @Override
    public Path getSandboxExecRoot() {
      return execRoot;
    }

    @Override
    public boolean writesOutputsInPlace() {
      return writesOutputsInPlace;
    }

    @Override
    public ImmutableList<String> getArguments() {
      return ImmutableList.of("tool.exe");
    }

    @Override
    public ImmutableMap<String, String> getEnvironment() {
      return ImmutableMap.of();
    }

    @Nullable
    @Override
    public Path getStatisticsPath() {
      return null;
    }

    @Nullable
    @Override
    public Path getSandboxDebugPath() {
      return null;
    }

    @Override
    public String getMnemonic() {
      return "Test";
    }

    @Override
    public void createFileSystem() {
      events.add("createFileSystem");
    }

    @Override
    public void copyOutputs(Path targetExecRoot) {
      events.add("copyOutputs");
    }

    @Override
    public void delete() {
      events.add("delete");
    }
  }

  private static final class RecordingSpawnExecutionContext implements SpawnExecutionContext {
    private final FileOutErr fileOutErr;
    private final List<String> events;
    private final boolean interruptOnLock;

    RecordingSpawnExecutionContext(
        FileOutErr fileOutErr, List<String> events, boolean interruptOnLock) {
      this.fileOutErr = fileOutErr;
      this.events = events;
      this.interruptOnLock = interruptOnLock;
    }

    @Override
    public int getId() {
      return 1;
    }

    @Override
    public void setDigest(Digest digest) {}

    @Nullable
    @Override
    public Digest getDigest() {
      return null;
    }

    @Override
    public ListenableFuture<Void> prefetchInputs() {
      return immediateVoidFuture();
    }

    @Override
    public void lockOutputFiles(int exitCode, String errorMessage, FileOutErr outErr)
        throws InterruptedException {
      events.add("lockOutputFiles");
      if (interruptOnLock) {
        throw new InterruptedException("remote branch won dynamic race");
      }
    }

    @Override
    public boolean speculating() {
      return true;
    }

    @Override
    public InputMetadataProvider getInputMetadataProvider() {
      return mock(InputMetadataProvider.class);
    }

    @Override
    public Duration getTimeout() {
      return Duration.ZERO;
    }

    @Override
    public FileOutErr getFileOutErr() {
      return fileOutErr;
    }

    @Override
    public SortedMap<PathFragment, ActionInput> getInputMapping(boolean willAccessRepeatedly) {
      return new TreeMap<>();
    }

    @Override
    public ImmutableMap<String, String> getClientEnv() {
      return ImmutableMap.of();
    }

    @Override
    public void report(ProgressStatus progress) {}

    @Override
    public boolean isRewindingEnabled() {
      return false;
    }

    @Override
    public void checkForLostInputs() {}

    @Nullable
    @Override
    public <T extends ActionContext> T getContext(Class<T> identifyingType) {
      return null;
    }

    @Nullable
    @Override
    public FileSystem getActionFileSystem() {
      return null;
    }
  }

  private static final class FinishedSubprocess implements Subprocess {
    @Override
    public boolean destroy() {
      return false;
    }

    @Override
    public int exitValue() {
      return 0;
    }

    @Override
    public boolean finished() {
      return true;
    }

    @Override
    public boolean isAlive() {
      return false;
    }

    @Override
    public boolean timedout() {
      return false;
    }

    @Override
    public void waitFor() {}

    @Override
    public OutputStream getOutputStream() {
      return ByteStreams.nullOutputStream();
    }

    @Override
    public InputStream getInputStream() {
      return new ByteArrayInputStream(new byte[0]);
    }

    @Override
    public InputStream getErrorStream() {
      return new ByteArrayInputStream(new byte[0]);
    }

    @Override
    public void close() {}

    @Override
    public long getProcessId() {
      return 0;
    }
  }
}
