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
import static org.junit.Assert.assertThrows;

import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Sets;
import com.google.devtools.build.lib.actions.ActionExecutionContext;
import com.google.devtools.build.lib.actions.ActionExecutionException;
import com.google.devtools.build.lib.actions.ActionInputMap;
import com.google.devtools.build.lib.actions.ActionResult;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.BuildFailedException;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.util.TestAction;
import com.google.devtools.build.lib.clock.BlazeClock;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.util.io.FileOutErr;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import java.io.FilterOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.util.Set;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Timestamp builder tests for inputs that are only discovered after an action was executed. */
@RunWith(JUnit4.class)
public class LateDiscoveredInputsTest extends TimestampBuilderTestCase {

  private final Set<PathFragment> filesOpenForWriting = Sets.newConcurrentHashSet();

  @Override
  protected FileSystem createFileSystem() {
    return new InMemoryFileSystem(BlazeClock.instance(), DigestHashFunction.SHA256) {
      @Override
      public OutputStream getOutputStream(PathFragment path, boolean append, boolean internal)
          throws IOException {
        OutputStream out = super.getOutputStream(path, append, internal);
        filesOpenForWriting.add(path);
        return new FilterOutputStream(out) {
          @Override
          public void close() throws IOException {
            super.close();
            filesOpenForWriting.remove(path);
          }
        };
      }
    };
  }

  @Test
  public void unreadableInputDiscoveredAfterExecution_reportsActionFailure() throws Exception {
    reporter.removeHandler(failFastHandler);
    Artifact late = createSourceArtifact("blocked/header.h");
    var dir = late.getPath().getParentDirectory();
    dir.createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(late.getPath(), "header");
    dir.setExecutable(false);
    Artifact output = createDerivedArtifact("out");
    registerAction(
        new LateInputDiscoveringAction(
            TestAction.NO_EFFECT,
            NestedSetBuilder.emptySet(Order.STABLE_ORDER),
            ImmutableSet.of(output),
            late,
            /* inputMetadataProvider= */ new AtomicReference<>()));

    BuildFailedException failure =
        assertThrows(BuildFailedException.class, () -> buildArtifacts(cachingBuilder(), output));
    assertThat(failure).hasMessageThat().contains("discovered input");
    assertContainsEvent("blocked/header.h");
  }

  /**
   * The action file system reads the {@link ActionInputMap} that backs the {@link
   * InputMetadataProvider} handed to the action, and it outlives the action: build events
   * referencing it are uploaded asynchronously. Since the map is only thread-compatible, inputs
   * discovered after execution must not be added to it. See
   * https://github.com/bazelbuild/bazel/issues/30683.
   */
  @Test
  public void inputsDiscoveredAfterExecution_notAddedToInputMetadataProviderOfAction()
      throws Exception {
    Artifact hello = createSourceArtifact("hello");
    hello.getPath().getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(hello.getPath(), "content1");
    Artifact late = createSourceArtifact("late");
    FileSystemUtils.writeContentAsLatin1(late.getPath(), "late1");
    Artifact goodbye = createDerivedArtifact("goodbye");

    Button button = new Button();
    AtomicReference<InputMetadataProvider> inputMetadataProvider = new AtomicReference<>();
    registerAction(
        new LateInputDiscoveringAction(
            button,
            NestedSetBuilder.create(Order.STABLE_ORDER, hello),
            ImmutableSet.of(goodbye),
            late,
            inputMetadataProvider));

    button.pressed = false;
    buildArtifacts(cachingBuilder(), goodbye);
    assertThat(button.pressed).isTrue(); // built

    assertThat(inputMetadataProvider.get().getInput(late.getExecPath())).isNull();

    // The late-discovered input is still tracked by the action cache.
    button.pressed = false;
    buildArtifacts(cachingBuilder(), goodbye);
    assertThat(button.pressed).isFalse(); // not rebuilt

    FileSystemUtils.writeContentAsLatin1(late.getPath(), "late2");

    button.pressed = false;
    buildArtifacts(cachingBuilder(), goodbye);
    assertThat(button.pressed).isTrue(); // rebuilt
  }

  /**
   * Looking up an input discovered after execution requires a Skyframe restart. On Windows, output
   * files left open at that point can't be deleted by the next build. See
   * https://github.com/bazelbuild/bazel/issues/33501.
   */
  @Test
  public void inputsDiscoveredAfterExecution_actionOutputFilesClosed() throws Exception {
    Artifact late = createSourceArtifact("late");
    late.getPath().getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(late.getPath(), "late");
    Artifact goodbye = createDerivedArtifact("goodbye");

    AtomicReference<FileOutErr> fileOutErr = new AtomicReference<>();
    registerAction(
        new LateInputDiscoveringAction(
            TestAction.NO_EFFECT,
            NestedSetBuilder.emptySet(Order.STABLE_ORDER),
            ImmutableSet.of(goodbye),
            late,
            /* inputMetadataProvider= */ new AtomicReference<>()) {
          @Override
          public ActionResult execute(ActionExecutionContext actionExecutionContext)
              throws ActionExecutionException, InterruptedException {
            fileOutErr.set(actionExecutionContext.getFileOutErr());
            fileOutErr.get().printOutLn("stdout");
            fileOutErr.get().printErrLn("stderr");
            return super.execute(actionExecutionContext);
          }
        });

    buildArtifacts(cachingBuilder(), goodbye);

    assertThat(fileOutErr.get().outAsLatin1()).isEqualTo("stdout\n");
    assertThat(fileOutErr.get().errAsLatin1()).isEqualTo("stderr\n");
    assertThat(filesOpenForWriting).isEmpty();
  }

  /** A {@link TestAction} that only learns about {@code late} once it has been executed. */
  private static class LateInputDiscoveringAction extends TestAction {
    private final Artifact late;
    private final AtomicReference<InputMetadataProvider> inputMetadataProvider;

    LateInputDiscoveringAction(
        Runnable effect,
        NestedSet<Artifact> inputs,
        ImmutableSet<Artifact> outputs,
        Artifact late,
        AtomicReference<InputMetadataProvider> inputMetadataProvider) {
      super(effect, inputs, outputs);
      this.late = late;
      this.inputMetadataProvider = inputMetadataProvider;
    }

    @Override
    public boolean discoversInputs() {
      return true;
    }

    @Override
    public NestedSet<Artifact> discoverInputs(ActionExecutionContext actionExecutionContext) {
      return NestedSetBuilder.emptySet(Order.STABLE_ORDER);
    }

    @Override
    public ActionResult execute(ActionExecutionContext actionExecutionContext)
        throws ActionExecutionException, InterruptedException {
      inputMetadataProvider.set(actionExecutionContext.getInputMetadataProvider());
      ActionResult result = super.execute(actionExecutionContext);
      updateInputs(
          NestedSetBuilder.<Artifact>stableOrder()
              .addTransitive(getMandatoryInputs())
              .add(late)
              .build());
      return result;
    }
  }
}
