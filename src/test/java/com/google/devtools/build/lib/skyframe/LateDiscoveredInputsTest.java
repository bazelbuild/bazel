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

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Maps;
import com.google.common.collect.Sets;
import com.google.devtools.build.lib.actions.ActionExecutionContext;
import com.google.devtools.build.lib.actions.ActionExecutionException;
import com.google.devtools.build.lib.actions.ActionInputMap;
import com.google.devtools.build.lib.actions.ActionResult;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.Artifact.SourceArtifact;
import com.google.devtools.build.lib.actions.BuildFailedException;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.PackageRootResolver;
import com.google.devtools.build.lib.actions.util.ActionsTestUtil.FakeArtifactResolverBase;
import com.google.devtools.build.lib.actions.util.TestAction;
import com.google.devtools.build.lib.clock.BlazeClock;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.collect.nestedset.SourceArtifactBatches;
import com.google.devtools.build.lib.util.io.FileOutErr;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.FileSystem;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.inmemoryfs.InMemoryFileSystem;
import com.google.devtools.build.skyframe.EvaluationProgressReceiver;
import com.google.devtools.build.skyframe.SkyKey;
import java.io.FilterOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;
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
            ImmutableList.of(late),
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
            ImmutableList.of(late),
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
            ImmutableList.of(late),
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

  @Test
  public void sharedLateSources() throws Exception {
    checkSharedSources(/* restoreCache= */ false);
  }

  @Test
  public void sharedLateSourcesWithSchedulingDependencies() throws Exception {
    checkSharedSources(
        /* restoreCache= */ false, createSourceFile("declared.h"), createSourceFile("other.h"));
  }

  @Test
  public void sharedCachedSources() throws Exception {
    checkSharedSources(/* restoreCache= */ true);
  }

  private ImmutableList<Artifact> createHeaders(int count) throws IOException {
    var result = ImmutableList.<Artifact>builderWithExpectedSize(count);
    for (int i = 0; i < count; ++i) {
      result.add(createSourceFile("sdk/" + i + ".h"));
    }
    return result.build();
  }

  private void clearActionsAndResolveCachedInputs() {
    clearActions();
    cachedInputResolver =
        new FakeArtifactResolverBase() {
          @Override
          public Map<PathFragment, SourceArtifact> resolveSourceArtifacts(
              Iterable<PathFragment> paths, PackageRootResolver resolver) {
            return Maps.toMap(
                paths, path -> (SourceArtifact) createSourceArtifact(path.getPathString()));
          }
        };
  }

  private void checkSharedSources(boolean restoreCache, Artifact... schedulingDeps)
      throws Exception {
    var headers = createHeaders(33);
    var shared = headers.subList(0, 32);
    var declared =
        ImmutableList.of(
            createSourceFile("one.cc"), createSourceFile("two.cc"), createSourceFile("three.cc"));
    var consumers = new Counter();
    var other = new Counter();
    if (restoreCache) {
      var first = registerConsumer("one", consumers, declared.get(0), shared, schedulingDeps);
      var second = registerConsumer("two", consumers, declared.get(1), shared, schedulingDeps);
      var third = registerConsumer("three", other, declared.get(2), headers.subList(1, 33));
      buildArtifacts(
          cachingBuilder(),
          first.getPrimaryOutput(),
          second.getPrimaryOutput(),
          third.getPrimaryOutput());
      clearActionsAndResolveCachedInputs();
    }

    var one = registerConsumer("one", consumers, declared.get(0), shared, schedulingDeps);
    var two = registerConsumer("two", consumers, declared.get(1), shared, schedulingDeps);
    var three = registerConsumer("three", other, declared.get(2), headers.subList(1, 33));
    Artifact[] outputs = {one.getPrimaryOutput(), two.getPrimaryOutput(), three.getPrimaryOutput()};
    var builder = cachingBuilder();
    buildArtifacts(builder, outputs);

    assertSharedBatch(builder, outputs, declared, shared);
    assertThat(consumers.count).isEqualTo(2);
    assertThat(other.count).isEqualTo(1);

    modifySourceFile(headers.getFirst());
    buildArtifacts(builder, outputs);
    assertSharedBatch(builder, outputs, declared, shared);
    assertThat(consumers.count).isEqualTo(4);
    assertThat(other.count).isEqualTo(1);
  }

  private static void assertSharedBatch(
      BuilderWithResult builder,
      Artifact[] outputs,
      ImmutableList<Artifact> declared,
      ImmutableList<Artifact> sources)
      throws InterruptedException {
    var graph = builder.getLatestResult().getWalkableGraph();
    var batch = SourceArtifactBatches.batch(sources);
    assertThat(graph.getDirectDeps(batch)).containsExactlyElementsIn(sources);
    for (int i = 0; i < 2; ++i) {
      var deps = graph.getDirectDeps(Artifact.key(outputs[i]));
      assertThat(deps).containsAtLeast(declared.get(i), batch);
      assertThat(deps).containsNoneIn(sources);
    }
    assertThat(graph.getDirectDeps(Artifact.key(outputs[2]))).doesNotContain(batch);
  }

  @Test
  public void cachedSourceError_abortsBeforeSchedulingProducer() throws Exception {
    reporter.removeHandler(failFastHandler);
    var generated = createDerivedArtifact("generated.h");
    createActionButton(NestedSetBuilder.emptySet(Order.STABLE_ORDER), ImmutableSet.of(generated));
    var headers = createHeaders(32);
    var original = registerConsumer("out", new Counter(), generated, headers);
    buildArtifacts(cachingBuilder(), original.getPrimaryOutput());
    clearActionsAndResolveCachedInputs();

    var regenerated = createDerivedArtifact("generated.h");
    createActionButton(NestedSetBuilder.emptySet(Order.STABLE_ORDER), ImmutableSet.of(regenerated));
    var bad = headers.getFirst();
    // The header was discovered on the first build and is now also declared.
    var consumer =
        registerConsumer("out", new Counter(), regenerated, headers, bad, headers.getLast());
    var probe = createDerivedArtifact("probe");
    createActionButton(NestedSetBuilder.create(Order.STABLE_ORDER, bad), ImmutableSet.of(probe));
    bad.getPath().setReadable(false);
    var scheduled = new AtomicBoolean();
    var builder =
        createBuilder(
            inMemoryCache,
            1,
            /* keepGoing= */ false,
            new EvaluationProgressReceiver() {
              @Override
              public void enqueueing(SkyKey key) {
                if (key.equals(Artifact.key(regenerated))) {
                  scheduled.set(true);
                }
              }
            });
    // Record the input error without evaluating the batch.
    assertThrows(BuildFailedException.class, () -> buildArtifacts(builder, probe));
    assertThat(builder.getLatestResult().getWalkableGraph().getException(bad)).isNotNull();

    assertThrows(
        BuildFailedException.class, () -> buildArtifacts(builder, consumer.getPrimaryOutput()));
    assertThat(scheduled.get()).isFalse();
  }

  @Test
  public void removedCachedHeader_doesNotPreventRediscovery() throws Exception {
    var declared = createSourceFile("main.cc");
    var headers = createHeaders(32);
    var executions = new Counter();
    var original = registerConsumer("out", executions, declared, headers);
    buildArtifacts(cachingBuilder(), original.getPrimaryOutput());
    clearActionsAndResolveCachedInputs();
    headers.getFirst().getPath().delete();
    var consumer = registerConsumer("out", executions, declared, headers.subList(1, 32));

    buildArtifacts(cachingBuilder(), consumer.getPrimaryOutput());

    assertThat(executions.count).isEqualTo(2);
    assertThat(consumer.getInputs().toList()).doesNotContain(headers.getFirst());
  }

  @Test
  public void unreadableLateBatchMember_isNamedInActionFailure() throws Exception {
    reporter.removeHandler(failFastHandler);
    var headers = createHeaders(32);
    headers.getFirst().getPath().setReadable(false);
    var action = registerConsumer("out", new Counter(), createSourceFile("cc"), headers);

    var failure =
        assertThrows(
            BuildFailedException.class,
            () -> buildArtifacts(cachingBuilder(), action.getPrimaryOutput()));
    assertThat(failure).hasMessageThat().contains("discovered input");
    assertContainsEvent("sdk/0.h");
  }

  private LateInputDiscoveringAction registerConsumer(
      String name,
      Counter counter,
      Artifact declared,
      ImmutableList<Artifact> inputs,
      Artifact... schedulingDeps)
      throws Exception {
    var deps = NestedSetBuilder.create(Order.STABLE_ORDER, schedulingDeps);
    return registerAction(
        new LateInputDiscoveringAction(
            counter,
            NestedSetBuilder.create(Order.STABLE_ORDER, declared),
            ImmutableSet.of(createDerivedArtifact(name)),
            inputs,
            new AtomicReference<>()) {
          @Override
          public NestedSet<Artifact> getSchedulingDependencies() {
            return deps;
          }
        });
  }

  /** A {@link TestAction} that only learns about {@code late} once it has been executed. */
  private static class LateInputDiscoveringAction extends TestAction {
    private final ImmutableList<Artifact> late;
    private final AtomicReference<InputMetadataProvider> inputMetadataProvider;

    LateInputDiscoveringAction(
        Runnable effect,
        NestedSet<Artifact> inputs,
        ImmutableSet<Artifact> outputs,
        ImmutableList<Artifact> late,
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
              .addAll(late)
              .build());
      return result;
    }
  }
}
