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
import static com.google.devtools.build.lib.actions.util.ActionCacheTestHelper.AMNESIAC_CACHE;
import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.Assert.assertThrows;
import static org.mockito.Mockito.mock;

import com.google.common.collect.ImmutableSet;
import com.google.common.collect.ImmutableSetMultimap;
import com.google.devtools.build.lib.actions.ActionExecutionContext;
import com.google.devtools.build.lib.actions.ActionExecutionException;
import com.google.devtools.build.lib.actions.ActionResult;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.Artifact.TreeArtifact;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.BuildFailedException;
import com.google.devtools.build.lib.actions.LostInputsExecException;
import com.google.devtools.build.lib.actions.util.TestAction;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.clock.BlazeClock;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.remote.AbstractActionInputPrefetcher;
import com.google.devtools.build.lib.remote.RemoteRewoundActionSynchronizer;
import com.google.devtools.build.lib.skyframe.rewinding.RewindableGraphInconsistencyReceiver;
import com.google.devtools.build.lib.util.CrashFailureDetails;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.LocalOutputService;
import com.google.devtools.build.lib.vfs.OutputService;
import com.google.devtools.build.lib.vfs.OutputService.RewoundActionSynchronizer;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.skyframe.WalkableGraph;
import java.io.IOException;
import java.io.UncheckedIOException;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Tests for the outputs that a rewound action leaves behind when it doesn't complete again. */
@RunWith(JUnit4.class)
public final class RewoundActionOutputsTest extends TimestampBuilderTestCase {

  /** The output that can't be deleted, if any. */
  private volatile PathFragment undeletablePath;

  private RewoundActionSynchronizer rewoundActionSynchronizer = RewoundActionSynchronizer.NOOP;

  @Override
  protected FileSystem createFileSystem() {
    return new InMemoryFileSystem(BlazeClock.instance(), DigestHashFunction.SHA256) {
      @Override
      public boolean delete(PathFragment path) throws IOException {
        if (path.equals(undeletablePath)) {
          throw new IOException("file is in use");
        }
        return super.delete(path);
      }
    };
  }

  @Override
  protected OutputService createOutputService(BlazeDirectories directories) {
    return new LocalOutputService(directories) {
      @Override
      public RewoundActionSynchronizer getRewoundActionSynchronizer() {
        return rewoundActionSynchronizer;
      }
    };
  }

  @Before
  public void enableRewinding() throws Exception {
    options.parse("--rewind_lost_inputs");
    graphInconsistencyReceiver =
        new RewindableGraphInconsistencyReceiver(
            /* heuristicallyDropNodes= */ false, /* skymeldInconsistenciesExpected= */ false);
    reporter.removeHandler(failFastHandler);
  }

  @Test
  public void rewoundActionFails_partialOutputDeleted() throws Exception {
    Artifact foo = createDerivedArtifact("foo");
    Artifact bar = createDerivedArtifact("bar");
    registerAction(
        new FakeAction(
            emptyNestedSet,
            foo,
            (action, execution) -> {
              if (execution == 1) {
                write(foo, "foo");
                return;
              }
              write(foo, "fo");
              throw new IOException("disk full");
            }));
    registerAction(losesInputOnce(foo, bar));

    assertThrows(BuildFailedException.class, () -> buildArtifacts(amnesiacBuilder(), bar));

    assertContainsEvent("disk full");
    assertThat(foo.getPath().exists()).isFalse();
  }

  @Test
  public void rewoundActionFails_partialTreeDeleted() throws Exception {
    ArtifactRoot root = createDerivedArtifact("tree").getRoot();
    TreeArtifact tree =
        TreeArtifact.create(root, root.getExecPath().getRelative("tree"), ACTION_LOOKUP_KEY);
    Artifact bar = createDerivedArtifact("bar");
    registerAction(
        new FakeAction(
            emptyNestedSet,
            tree,
            (action, execution) -> {
              FileSystemUtils.writeContent(tree.getPath().getChild("child"), UTF_8, "foo");
              if (execution == 1) {
                return;
              }
              // Not part of the metadata that consumers may have obtained.
              FileSystemUtils.writeContent(tree.getPath().getChild("temporary"), UTF_8, "fo");
              throw new IOException("disk full");
            }));
    registerAction(losesInputOnce(tree, bar));

    assertThrows(BuildFailedException.class, () -> buildArtifacts(amnesiacBuilder(), bar));

    assertContainsEvent("disk full");
    assertThat(tree.getPath().getChild("child").exists()).isFalse();
    assertThat(tree.getPath().getChild("temporary").exists()).isFalse();
  }

  @Test
  public void rewoundActionFails_partialOutputDeletedAfterUploadHasEnded() throws Exception {
    // The graph is only used for actions that have inputs and execute after another action has been
    // rewound, which this test doesn't have.
    var remoteSynchronizer =
        new RemoteRewoundActionSynchronizer(
            mock(AbstractActionInputPrefetcher.class), mock(WalkableGraph.class));
    rewoundActionSynchronizer = remoteSynchronizer;
    Artifact foo = createDerivedArtifact("foo");
    Artifact bar = createDerivedArtifact("bar");
    var upload =
        new RemoteRewoundActionSynchronizer.Cancellable() {
          private boolean cancelled = false;
          private boolean endedBeforeDeletion = false;

          @Override
          public void requestCancellation() {
            cancelled = true;
          }

          @Override
          public void awaitCompletion() {
            try {
              endedBeforeDeletion = foo.getPath().exists();
            } catch (IOException e) {
              throw new UncheckedIOException(e);
            }
          }
        };
    registerAction(
        new FakeAction(
            emptyNestedSet,
            foo,
            (action, execution) -> {
              write(foo, "foo");
              if (execution == 1) {
                return;
              }
              // One spawn has succeeded and its outputs are uploaded while the next one fails.
              var unused = remoteSynchronizer.registerOutputUploadTask(action, upload);
              throw new IOException("disk full");
            }));
    registerAction(losesInputOnce(foo, bar));

    assertThrows(BuildFailedException.class, () -> buildArtifacts(amnesiacBuilder(), bar));

    assertContainsEvent("disk full");
    assertThat(upload.cancelled).isTrue();
    assertThat(upload.endedBeforeDeletion).isTrue();
    assertThat(foo.getPath().exists()).isFalse();
  }

  @Test
  public void rewoundActionLosesInput_partialOutputDeletedBeforeInputIsRecreated()
      throws Exception {
    Artifact dep = createDerivedArtifact("dep");
    Artifact foo = createDerivedArtifact("foo");
    Artifact bar = createDerivedArtifact("bar");
    registerAction(
        new FakeAction(
            emptyNestedSet,
            dep,
            (action, execution) -> {
              if (execution == 2) {
                assertThat(foo.getPath().exists()).isFalse();
              }
              write(dep, "dep");
            }));
    registerAction(
        new FakeAction(
            NestedSetBuilder.create(Order.STABLE_ORDER, dep),
            foo,
            (action, execution) -> {
              if (execution == 2) {
                write(foo, "fo");
                throw lostInput(action, dep);
              }
              write(foo, "foo");
            }));
    registerAction(losesInputOnce(foo, bar));

    buildArtifacts(amnesiacBuilder(), bar);

    assertThat(FileSystemUtils.readContent(bar.getPath(), UTF_8)).isEqualTo("foo");
  }

  @Test
  public void rewoundActionFails_partialOutputCannotBeDeleted_stopsBuildWithKeepGoing()
      throws Exception {
    Artifact foo = createDerivedArtifact("foo");
    Artifact bar = createDerivedArtifact("bar");
    registerAction(
        new FakeAction(
            emptyNestedSet,
            foo,
            (action, execution) -> {
              if (execution == 1) {
                write(foo, "foo");
                return;
              }
              write(foo, "fo");
              undeletablePath = foo.getPath().asFragment();
              throw new IOException("disk full");
            }));
    registerAction(losesInputOnce(foo, bar));
    BuilderWithResult builder =
        createBuilder(AMNESIAC_CACHE, /* threadCount= */ 1, /* keepGoing= */ true);

    assertThrows(BuildFailedException.class, () -> buildArtifacts(builder, bar));

    assertContainsEvent(
        "failed to delete incomplete output files of rewound action: file is in use");
    assertThat(builder.getLatestResult().getCatastrophe()).isNotNull();
  }

  @Test
  public void rewoundActionInterrupted_partialOutputCannotBeDeleted_buildInterrupted()
      throws Exception {
    Artifact foo = createDerivedArtifact("foo");
    Artifact bar = createDerivedArtifact("bar");
    registerAction(
        new FakeAction(
            emptyNestedSet,
            foo,
            (action, execution) -> {
              if (execution == 1) {
                write(foo, "foo");
                return;
              }
              // With dynamic execution, a branch may still be writing after an interrupt.
              write(foo, "fo");
              undeletablePath = foo.getPath().asFragment();
              throw new InterruptedException();
            }));
    registerAction(losesInputOnce(foo, bar));

    assertThrows(InterruptedException.class, () -> buildArtifacts(amnesiacBuilder(), bar));

    assertDoesNotContainEvent("failed to delete incomplete output files");
  }

  @Test
  public void actionFailsWithoutRewinding_partialOutputKept() throws Exception {
    Artifact foo = createDerivedArtifact("foo");
    registerAction(
        new FakeAction(
            emptyNestedSet,
            foo,
            (action, execution) -> {
              write(foo, "fo");
              throw new IOException("disk full");
            }));

    assertThrows(BuildFailedException.class, () -> buildArtifacts(amnesiacBuilder(), foo));

    assertThat(FileSystemUtils.readContent(foo.getPath(), UTF_8)).isEqualTo("fo");
  }

  /** Returns an action that copies its input, but reports it as lost when it is first executed. */
  private static FakeAction losesInputOnce(Artifact input, Artifact output) {
    return new FakeAction(
        NestedSetBuilder.create(Order.STABLE_ORDER, input),
        output,
        (action, execution) -> {
          if (execution == 1) {
            throw lostInput(action, input);
          }
          write(output, FileSystemUtils.readContent(input.getPath(), UTF_8));
        });
  }

  private static ActionExecutionException lostInput(FakeAction action, Artifact input) {
    return ActionExecutionException.fromExecException(
        new LostInputsExecException(ImmutableSetMultimap.of("digest", input)), action);
  }

  private static void write(Artifact output, String content) throws IOException {
    FileSystemUtils.writeContent(output.getPath(), UTF_8, content);
  }

  /** An action whose behavior depends on how many times it has been executed. */
  private static final class FakeAction extends TestAction {
    interface Behavior {
      void run(FakeAction action, int execution)
          throws ActionExecutionException, InterruptedException, IOException;
    }

    private final Behavior behavior;
    private int executions = 0;

    FakeAction(NestedSet<Artifact> inputs, Artifact output, Behavior behavior) {
      super(NO_EFFECT, inputs, ImmutableSet.of(output));
      this.behavior = behavior;
    }

    @Override
    public ActionResult execute(ActionExecutionContext actionExecutionContext)
        throws ActionExecutionException, InterruptedException {
      try {
        behavior.run(this, ++executions);
      } catch (IOException e) {
        throw new ActionExecutionException(
            e, this, /* catastrophe= */ false, CrashFailureDetails.detailedExitCodeForThrowable(e));
      }
      return ActionResult.EMPTY;
    }
  }
}
