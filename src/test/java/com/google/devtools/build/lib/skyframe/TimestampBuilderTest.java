// Copyright 2015 The Bazel Authors. All rights reserved.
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
import com.google.common.collect.ImmutableSetMultimap;
import com.google.devtools.build.lib.actions.ActionExecutionContext;
import com.google.devtools.build.lib.actions.ActionExecutionException;
import com.google.devtools.build.lib.actions.ActionKeyContext;
import com.google.devtools.build.lib.actions.ActionResult;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.ArtifactFactory;
import com.google.devtools.build.lib.actions.ArtifactRoot;
import com.google.devtools.build.lib.actions.BuildFailedException;
import com.google.devtools.build.lib.actions.FileStateValue;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.LostInputsExecException;
import com.google.devtools.build.lib.actions.util.TestAction;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.collect.nestedset.ArtifactNestedSetKey;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.skyframe.rewinding.RewindableGraphInconsistencyReceiver;
import com.google.devtools.build.lib.testutil.BlazeTestUtils;
import com.google.devtools.build.lib.util.Fingerprint;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Root;
import com.google.devtools.build.lib.vfs.RootedPath;
import com.google.devtools.build.skyframe.ErrorInfo;
import com.google.devtools.build.skyframe.EvaluationProgressReceiver;
import com.google.devtools.build.skyframe.GroupedDeps;
import com.google.devtools.build.skyframe.NodeEntry.DirtyType;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;
import java.io.IOException;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Predicate;
import javax.annotation.Nullable;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Test suite for TimestampBuilder. */
@RunWith(JUnit4.class)
public class TimestampBuilderTest extends TimestampBuilderTestCase {
  /** The most recently recorded direct Skyframe dependencies of each action. */
  private final Map<SkyKey, ImmutableSet<SkyKey>> actionDeps = new ConcurrentHashMap<>();

  /** SkyKeys dirtied via {@link DirtyType#REWIND} during the build. */
  private final Set<SkyKey> rewoundKeys = ConcurrentHashMap.newKeySet();

  private final EvaluationProgressReceiver actionDepsRecorder =
      new EvaluationProgressReceiver() {
        @Override
        public void dirtied(SkyKey skyKey, DirtyType dirtyType) {
          if (dirtyType == DirtyType.REWIND) {
            rewoundKeys.add(skyKey);
          }
        }

        @Override
        public void evaluated(
            SkyKey skyKey,
            EvaluationState state,
            @Nullable SkyValue newValue,
            @Nullable ErrorInfo newError,
            @Nullable GroupedDeps directDeps) {
          if (skyKey.functionName().equals(SkyFunctions.ACTION_EXECUTION) && directDeps != null) {
            actionDeps.put(skyKey, ImmutableSet.copyOf(directDeps.getAllElementsAsIterable()));
          }
        }
      };

  private static NestedSet<Artifact> asNestedSet(Artifact... artifacts) {
    return NestedSetBuilder.create(Order.STABLE_ORDER, artifacts);
  }

  @Test
  public void testAmnesiacBuilderAlwaysRebuilds() throws Exception {
    // [action] -> hello
    Artifact hello = createDerivedArtifact("hello");
    Button button = createActionButton(emptyNestedSet, ImmutableSet.of(hello));

    button.pressed = false;
    buildArtifacts(amnesiacBuilder(), hello);
    assertThat(button.pressed).isTrue(); // built

    button.pressed = false;
    buildArtifacts(amnesiacBuilder(), hello);
    assertThat(button.pressed).isTrue(); // rebuilt
  }

  // If we re-use the same builder (even an "amnesiac" builder), it remembers
  // which Actions it has already visited, and doesn't revisit them, even if
  // they would otherwise be rebuilt.
  //
  // That is, Builders conflate traversal and dependency analysis, and don't
  // revisit a node (traversal) even if it needs to be rebuilt (dependency
  // analysis).  We might want to separate these aspects.
  @Test
  public void testBuilderDoesntRevisitActions() throws Exception {
    // [action] -> hello
    Artifact hello = createDerivedArtifact("hello");
    Counter counter = createActionCounter(emptyNestedSet, ImmutableSet.of(hello));

    Builder amnesiacBuilder = amnesiacBuilder();

    counter.count = 0;
    buildArtifacts(amnesiacBuilder, hello, hello);
    assertThat(counter.count).isEqualTo(1); // built only once
  }

  @Test
  public void testBuildingExistingSourcefileSuceeds() throws Exception {
    Artifact hello = createSourceArtifact("hello");
    BlazeTestUtils.makeEmptyFile(hello.getPath());
    buildArtifacts(cachingBuilder(), hello);
  }

  @Test
  public void testCachingBuilderCachesUntilReset() throws Exception {
    // [action] -> hello
    Artifact hello = createDerivedArtifact("hello");
    Button button = createActionButton(emptyNestedSet, ImmutableSet.of(hello));

    button.pressed = false;
    buildArtifacts(cachingBuilder(), hello);
    assertThat(button.pressed).isTrue(); // built

    button.pressed = false;
    buildArtifacts(cachingBuilder(), hello);
    assertThat(button.pressed).isFalse(); // not rebuilt

    inMemoryCache.reset();

    button.pressed = false;
    buildArtifacts(cachingBuilder(), hello);
    assertThat(button.pressed).isTrue(); // rebuilt
  }

  @Test
  public void testUnneededInputs() throws Exception {
    Artifact hello = createSourceArtifact("hello");
    hello.getPath().getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(hello.getPath(), "content1");
    Artifact optional = createSourceArtifact("hello.optional");
    Artifact goodbye = createDerivedArtifact("goodbye");
    Button button = createActionButton(asNestedSet(hello, optional), ImmutableSet.of(goodbye));

    button.pressed = false;
    buildArtifacts(cachingBuilder(), goodbye);
    assertThat(button.pressed).isTrue(); // built

    button.pressed = false;
    buildArtifacts(cachingBuilder(), goodbye);
    assertThat(button.pressed).isFalse(); // not rebuilt

    BlazeTestUtils.makeEmptyFile(optional.getPath());
    FileSystemUtils.writeContentAsLatin1(hello.getPath(), "content2");

    button.pressed = false;
    buildArtifacts(cachingBuilder(), goodbye);
    assertThat(button.pressed).isTrue(); // built

    button.pressed = false;
    buildArtifacts(cachingBuilder(), goodbye);
    assertThat(button.pressed).isFalse(); // not rebuilt

    optional.getPath().delete();
    FileSystemUtils.writeContentAsLatin1(hello.getPath(), "content3");

    button.pressed = false;
    buildArtifacts(cachingBuilder(), goodbye);
    assertThat(button.pressed).isTrue(); // built

    button.pressed = false;
    buildArtifacts(cachingBuilder(), goodbye);
    assertThat(button.pressed).isFalse(); // not rebuilt
  }

  @Test
  public void testModifyingInputCausesActionReexecution() throws Exception {
    // hello -> [action] -> goodbye
    Artifact hello = createSourceArtifact("hello");
    BlazeTestUtils.makeEmptyFile(hello.getPath());
    Artifact goodbye = createDerivedArtifact("goodbye");
    Button button = createActionButton(asNestedSet(hello), ImmutableSet.of(goodbye));

    button.pressed = false;
    buildArtifacts(cachingBuilder(), goodbye);
    assertThat(button.pressed).isTrue(); // built

    button.pressed = false;
    buildArtifacts(cachingBuilder(), goodbye);
    assertThat(button.pressed).isFalse(); // not rebuilt

    hello.getPath().setWritable(true);
    FileSystemUtils.writeContentAsLatin1(hello.getPath(), "new content");

    button.pressed = false;
    buildArtifacts(cachingBuilder(), goodbye);
    assertThat(button.pressed).isTrue(); // rebuilt

    button.pressed = false;
    buildArtifacts(cachingBuilder(), goodbye);
    assertThat(button.pressed).isFalse(); // not rebuilt
  }

  @Test
  public void testOnlyModifyingInputContentCausesReexecution() throws Exception {
    // hello -> [action] -> goodbye
    Artifact hello = createSourceArtifact("hello");
    // touch file to create the directory structure
    BlazeTestUtils.makeEmptyFile(hello.getPath());
    FileSystemUtils.writeContentAsLatin1(hello.getPath(), "content1");

    Artifact goodbye = createDerivedArtifact("goodbye");
    Button button = createActionButton(asNestedSet(hello), ImmutableSet.of(goodbye));

    button.pressed = false;
    buildArtifacts(cachingBuilder(), goodbye);
    assertThat(button.pressed).isTrue(); // built

    button.pressed = false;
    buildArtifacts(cachingBuilder(), goodbye);
    assertThat(button.pressed).isFalse(); // not rebuilt

    FileSystemUtils.touchFile(hello.getPath());

    button.pressed = false;
    buildArtifacts(cachingBuilder(), goodbye);
    assertThat(button.pressed).isFalse(); // still not rebuilt

    FileSystemUtils.writeContentAsLatin1(hello.getPath(), "content2");

    button.pressed = false;
    buildArtifacts(cachingBuilder(), goodbye);
    assertThat(button.pressed).isTrue(); // rebuilt

    button.pressed = false;
    buildArtifacts(cachingBuilder(), goodbye);
    assertThat(button.pressed).isFalse(); // not rebuilt
  }

  @Test
  public void testModifyingOutputCausesActionReexecution() throws Exception {
    // [action] -> hello
    Artifact hello = createDerivedArtifact("hello");
    Button button = createActionButton(emptyNestedSet, ImmutableSet.of(hello));

    button.pressed = false;
    buildArtifacts(cachingBuilder(), hello);
    assertThat(button.pressed).isTrue(); // built

    button.pressed = false;
    buildArtifacts(cachingBuilder(), hello);
    assertThat(button.pressed).isFalse(); // not rebuilt

    // Changing the *output* file 'hello' causes 'action' to re-execute, to make things consistent
    // again.
    hello.getPath().setWritable(true);
    FileSystemUtils.writeContentAsLatin1(hello.getPath(), "new content");

    button.pressed = false;
    buildArtifacts(cachingBuilder(), hello);
    assertThat(button.pressed).isTrue(); // rebuilt

    button.pressed = false;
    buildArtifacts(cachingBuilder(), hello);
    assertThat(button.pressed).isFalse(); // not rebuilt
  }

  @Test
  public void testBuildingTransitivePrerequisites() throws Exception {
    // hello -> [action1] -> wazuup -> [action2] -> goodbye
    Artifact hello = createSourceArtifact("hello");
    BlazeTestUtils.makeEmptyFile(hello.getPath());
    Artifact wazuup = createDerivedArtifact("wazuup");
    Button button1 = new Button();
    registerAction(new CopyingAction(button1, hello, wazuup));
    Artifact goodbye = createDerivedArtifact("goodbye");
    Button button2 = createActionButton(asNestedSet(wazuup), ImmutableSet.of(goodbye));

    button1.pressed = button2.pressed = false;
    buildArtifacts(cachingBuilder(), wazuup);
    assertThat(button1.pressed).isTrue(); // built wazuup
    assertThat(button2.pressed).isFalse(); // goodbye not built

    button1.pressed = button2.pressed = false;
    buildArtifacts(cachingBuilder(), wazuup);
    assertThat(button1.pressed).isFalse(); // wazuup not rebuilt
    assertThat(button2.pressed).isFalse(); // goodbye not built

    button1.pressed = button2.pressed = false;
    buildArtifacts(cachingBuilder(), goodbye);
    assertThat(button1.pressed).isFalse(); // wazuup not rebuilt
    assertThat(button2.pressed).isTrue(); // built goodbye

    button1.pressed = button2.pressed = false;
    buildArtifacts(cachingBuilder(), goodbye);
    assertThat(button1.pressed).isFalse(); // wazuup not rebuilt
    assertThat(button2.pressed).isFalse(); // goodbye not rebuilt

    hello.getPath().setWritable(true);
    FileSystemUtils.writeContentAsLatin1(hello.getPath(), "new content");

    button1.pressed = button2.pressed = false;
    buildArtifacts(cachingBuilder(), goodbye);
    assertThat(button1.pressed).isTrue(); // hello rebuilt
    assertThat(button2.pressed).isTrue(); // goodbye rebuilt
  }

  @Test
  public void testWillNotRebuildActionsWithEmptyListOfInputsSpuriously() throws Exception {

    Artifact anOutputFile = createDerivedArtifact("anOutputFile");
    Artifact anotherOutputFile = createDerivedArtifact("anotherOutputFile");

    Button aButton = createActionButton(emptyNestedSet, ImmutableSet.of(anOutputFile));
    Button anotherButton = createActionButton(emptyNestedSet, ImmutableSet.of(anotherOutputFile));

    buildArtifacts(cachingBuilder(), anOutputFile, anotherOutputFile);

    assertThat(aButton.pressed).isTrue();
    assertThat(anotherButton.pressed).isTrue();

    aButton.pressed = anotherButton.pressed = false;

    buildArtifacts(cachingBuilder(), anOutputFile, anotherOutputFile);

    assertThat(aButton.pressed).isFalse();
    assertThat(anotherButton.pressed).isFalse();
  }

  @Test
  public void testMissingSourceFileIsAnError() {
    // A missing input to an action must be treated as an error because there's
    // a risk that the action that consumes it will succeed, but with a
    // different behavior (imagine that it globs over the directory, for
    // example).  It's not ok to simply try the action and let the action
    // report "input file not found".
    //
    // (However, there are exceptions to this principle: C++ compilation
    // actions may depend on non-existent headers from stale .d files.  We need
    // to allow the action to proceed to execution in this case.)

    reporter.removeHandler(failFastHandler);
    // doesn't exist
    Artifact in =
        new Artifact.SourceArtifact(
            ArtifactRoot.asSourceRoot(Root.fromPath(fileSystem.getPath("/src"))),
            PathFragment.create("in/in"),
            () -> Label.parseCanonicalUnchecked("//in:in"));
    Artifact out = createDerivedArtifact("out");

    registerAction(new TestAction(TestAction.NO_EFFECT, asNestedSet(in), ImmutableSet.of(out)));

    BuildFailedException e =
        assertThrows(BuildFailedException.class, () -> buildArtifacts(amnesiacBuilder(), out));
    assertThat(e).hasMessageThat().contains("1 input file(s) do not exist");
  }

  /**
   * The inputs of an action that are also among its scheduling dependencies must not be requested
   * from Skyframe individually, which would add an edge per action and input. See
   * https://github.com/bazelbuild/bazel/issues/32456.
   */
  @Test
  public void discoveredSchedulingDependencies_notRequestedIndividually() throws Exception {
    Artifact first = createSourceFile("first.h");
    Artifact second = createSourceFile("second.h");
    NestedSet<Artifact> sharedHeaders = NestedSetBuilder.create(Order.STABLE_ORDER, first, second);
    Artifact oneHeader = createSourceFile("one.h");
    Artifact twoHeader = createSourceFile("two.h");
    Artifact one = createDerivedArtifact("one");
    Artifact two = createDerivedArtifact("two");
    AtomicInteger oneExecutions = new AtomicInteger();
    AtomicInteger twoExecutions = new AtomicInteger();
    registerAction(
        new SchedulingDependencyDiscoveringAction(
            oneExecutions::incrementAndGet, sharedHeaders, oneHeader, one));
    registerAction(
        new SchedulingDependencyDiscoveringAction(
            twoExecutions::incrementAndGet, sharedHeaders, twoHeader, two));

    BuilderWithResult builder =
        createBuilder(
            inMemoryCache, /* threadCount= */ 1, /* keepGoing= */ false, actionDepsRecorder);
    buildArtifacts(builder, one, two);

    assertThat(oneExecutions.get()).isEqualTo(1);
    assertThat(twoExecutions.get()).isEqualTo(1);
    for (Artifact output : ImmutableList.of(one, two)) {
      ImmutableSet<SkyKey> deps = actionDeps.get(Artifact.key(output));
      assertThat(deps).contains(ArtifactNestedSetKey.create(sharedHeaders));
      assertThat(deps).containsNoneOf(Artifact.key(first), Artifact.key(second));
    }
    // Discovered inputs that aren't scheduling dependencies are still requested individually.
    assertThat(actionDeps.get(Artifact.key(one))).contains(Artifact.key(oneHeader));
    assertThat(actionDeps.get(Artifact.key(two))).contains(Artifact.key(twoHeader));

    // Without the direct edges, a change to a discovered input that is a scheduling dependency
    // must still invalidate the actions in the same Skyframe graph.
    modifySourceFile(first);
    buildArtifacts(builder, one, two);
    assertThat(oneExecutions.get()).isEqualTo(2);
    assertThat(twoExecutions.get()).isEqualTo(2);

    modifySourceFile(oneHeader);
    buildArtifacts(builder, one, two);
    assertThat(oneExecutions.get()).isEqualTo(3);
    assertThat(twoExecutions.get()).isEqualTo(2);

    buildArtifacts(builder, one, two);
    assertThat(oneExecutions.get()).isEqualTo(3);
    assertThat(twoExecutions.get()).isEqualTo(2);
  }

  @Test
  public void schedulingDependenciesFromActionCache_notRequestedIndividually() throws Exception {
    // The action cache records discovered derived inputs by exec path and resolves them via
    // Action#getAllowedDerivedInputs, so this test uses generated headers.
    artifactResolver = new ArtifactFactory(outputBase.getRelative("execroot"), "out");
    Artifact first = createDerivedArtifact("first.h");
    Artifact second = createDerivedArtifact("second.h");
    registerAction(
        new TestAction(
            TestAction.NO_EFFECT,
            NestedSetBuilder.emptySet(Order.STABLE_ORDER),
            ImmutableSet.of(first)));
    registerAction(
        new TestAction(
            TestAction.NO_EFFECT,
            NestedSetBuilder.emptySet(Order.STABLE_ORDER),
            ImmutableSet.of(second)));
    NestedSet<Artifact> sharedHeaders = NestedSetBuilder.create(Order.STABLE_ORDER, first, second);
    Artifact one = createDerivedArtifact("one");
    AtomicInteger executions = new AtomicInteger();
    SchedulingDependencyDiscoveringAction action =
        registerAction(
            new SchedulingDependencyDiscoveringAction(
                executions::incrementAndGet, sharedHeaders, /* otherDiscoveredInput= */ null, one));

    buildArtifacts(cachingBuilder(), one);
    assertThat(executions.get()).isEqualTo(1);

    // Simulate a server restart: the action is analyzed again and starts out with unknown inputs,
    // but the action cache still knows about the inputs it discovered.
    action.resetDiscoveredInputs();
    buildArtifacts(
        createBuilder(
            inMemoryCache, /* threadCount= */ 1, /* keepGoing= */ false, actionDepsRecorder),
        one);

    assertThat(executions.get()).isEqualTo(1); // action cache hit
    ImmutableSet<SkyKey> deps = actionDeps.get(Artifact.key(one));
    assertThat(deps).contains(ArtifactNestedSetKey.create(sharedHeaders));
    assertThat(deps).containsNoneOf(Artifact.key(first), Artifact.key(second));
  }

  @Test
  public void schedulingDependenciesFromActionCache_removedFromSchedulingDeps_addsDirectEdge()
      throws Exception {
    artifactResolver = new ArtifactFactory(outputBase.getRelative("execroot"), "out");
    Artifact first = createDerivedArtifact("first.h");
    Artifact second = createDerivedArtifact("second.h");
    for (Artifact header : ImmutableList.of(first, second)) {
      registerAction(
          new TestAction(
              TestAction.NO_EFFECT,
              NestedSetBuilder.emptySet(Order.STABLE_ORDER),
              ImmutableSet.of(header)));
    }
    NestedSet<Artifact> sharedHeaders = NestedSetBuilder.create(Order.STABLE_ORDER, first, second);
    Artifact one = createDerivedArtifact("one");
    AtomicInteger executions = new AtomicInteger();
    // Build 1: `first` and `second` are both in schedulingDependencies, so the action cache tags
    // both as scheduling-dependency discovered inputs.
    registerAction(
        new SchedulingDependencyDiscoveringAction(
            executions::incrementAndGet, sharedHeaders, /* otherDiscoveredInput= */ null, one));

    buildArtifacts(cachingBuilder(), one);
    assertThat(executions.get()).isEqualTo(1);

    // Simulate a server restart after a BUILD edit removes `first` from schedulingDependencies
    // (replacing it with `third`), while another target evaluates `first` in Skyframe so indirect
    // lookup finds it. On cache miss, the stale cached scheduling-dep metadata for `first` must
    // not pollute `inputArtifactData`: if the action still discovers `first`, it must add a direct
    // Skyframe edge to `first`.
    clearActions();
    Artifact restartedFirst = createDerivedArtifact("first.h");
    Artifact restartedSecond = createDerivedArtifact("second.h");
    Artifact restartedThird = createDerivedArtifact("third.h");
    for (Artifact header : ImmutableList.of(restartedFirst, restartedSecond, restartedThird)) {
      registerAction(
          new TestAction(
              TestAction.NO_EFFECT,
              NestedSetBuilder.emptySet(Order.STABLE_ORDER),
              ImmutableSet.of(header)));
    }
    NestedSet<Artifact> restartedSchedulingDeps =
        NestedSetBuilder.create(Order.STABLE_ORDER, restartedSecond, restartedThird);
    Artifact restartedOne = createDerivedArtifact("one");
    registerAction(
        new SchedulingDependencyDiscoveringAction(
            executions::incrementAndGet, restartedSchedulingDeps, restartedFirst, restartedOne));
    BuilderWithResult restartedBuilder =
        createBuilder(
            inMemoryCache, /* threadCount= */ 1, /* keepGoing= */ false, actionDepsRecorder);
    buildArtifacts(restartedBuilder, restartedFirst);
    buildArtifacts(restartedBuilder, restartedOne);

    assertThat(executions.get()).isEqualTo(2);
    assertThat(actionDeps.get(Artifact.key(restartedOne))).contains(Artifact.key(restartedFirst));
  }

  @Test
  public void discoveredInputLost_unrequestedNonLeafNestedSet_rewindsWithoutCrash()
      throws Exception {
    options.parse("--rewind_lost_inputs");
    graphInconsistencyReceiver =
        new RewindableGraphInconsistencyReceiver(
            /* heuristicallyDropNodes= */ false, /* skymeldInconsistenciesExpected= */ false);

    Artifact a = createDerivedArtifact("a.h");
    Artifact b = createDerivedArtifact("b.h");
    Artifact c = createDerivedArtifact("c.h");
    AtomicInteger aExecutions = new AtomicInteger();
    AtomicInteger bExecutions = new AtomicInteger();
    registerAction(
        new TestAction(
            aExecutions::incrementAndGet,
            NestedSetBuilder.emptySet(Order.STABLE_ORDER),
            ImmutableSet.of(a)));
    registerAction(
        new TestAction(
            bExecutions::incrementAndGet,
            NestedSetBuilder.emptySet(Order.STABLE_ORDER),
            ImmutableSet.of(b)));
    registerAction(
        new TestAction(
            TestAction.NO_EFFECT,
            NestedSetBuilder.emptySet(Order.STABLE_ORDER),
            ImmutableSet.of(c)));

    // Empty schedulingDependencies causes addDiscoveredInputs() to take the leaf-only fallback path
    // and never request ArtifactNestedSetKey(unrequestedSubSet). Rewinding a lost input inside
    // unrequestedSubSet must not put that nonexistent ArtifactNestedSetKey into the rewind graph.
    NestedSet<Artifact> unrequestedSubSet = NestedSetBuilder.create(Order.STABLE_ORDER, a, b);
    NestedSet<Artifact> discoveredInputs =
        NestedSetBuilder.<Artifact>stableOrder().addTransitive(unrequestedSubSet).add(c).build();
    Artifact out = createDerivedArtifact("out");
    AtomicInteger consumerAttempts = new AtomicInteger();
    SchedulingDependencyDiscoveringAction consumer =
        registerAction(
            new SchedulingDependencyDiscoveringAction(
                consumerAttempts::incrementAndGet,
                NestedSetBuilder.emptySet(Order.STABLE_ORDER),
                NestedSetBuilder.emptySet(Order.STABLE_ORDER),
                discoveredInputs,
                out));
    consumer.loseInputOnFirstExecute(a);

    buildArtifacts(
        createBuilder(
            inMemoryCache, /* threadCount= */ 1, /* keepGoing= */ false, actionDepsRecorder),
        out);

    assertThat(aExecutions.get()).isEqualTo(2);
    assertThat(bExecutions.get()).isEqualTo(1);
    assertThat(consumerAttempts.get()).isEqualTo(2);
    assertThat(rewoundKeys).doesNotContain(ArtifactNestedSetKey.create(unrequestedSubSet));
  }

  @Test
  public void discoveredInputLost_requestedNonLeafNestedSet_rewindsNestedSetAndProducer()
      throws Exception {
    options.parse("--rewind_lost_inputs");
    graphInconsistencyReceiver =
        new RewindableGraphInconsistencyReceiver(
            /* heuristicallyDropNodes= */ false, /* skymeldInconsistenciesExpected= */ false);

    Artifact h1 = createDerivedArtifact("h1.h");
    Artifact h2 = createDerivedArtifact("h2.h");
    Artifact m1 = createDerivedArtifact("m1.pcm");
    Artifact m2 = createDerivedArtifact("m2.pcm");
    AtomicInteger m1Executions = new AtomicInteger();
    AtomicInteger m2Executions = new AtomicInteger();
    for (Artifact header : ImmutableList.of(h1, h2)) {
      registerAction(
          new TestAction(
              TestAction.NO_EFFECT,
              NestedSetBuilder.emptySet(Order.STABLE_ORDER),
              ImmutableSet.of(header)));
    }
    registerAction(
        new TestAction(
            m1Executions::incrementAndGet,
            NestedSetBuilder.emptySet(Order.STABLE_ORDER),
            ImmutableSet.of(m1)));
    registerAction(
        new TestAction(
            m2Executions::incrementAndGet,
            NestedSetBuilder.emptySet(Order.STABLE_ORDER),
            ImmutableSet.of(m2)));

    // Non-empty schedulingDependencies causes addDiscoveredInputs() to request
    // ArtifactNestedSetKey(requiredModules) directly. When m1 is lost, handleLostInputs() must
    // include ArtifactNestedSetKey(requiredModules) in failedActionDeps so rewinding dirties it.
    NestedSet<Artifact> schedulingDeps = NestedSetBuilder.create(Order.STABLE_ORDER, h1, h2);
    NestedSet<Artifact> requiredModules = NestedSetBuilder.create(Order.STABLE_ORDER, m1, m2);
    NestedSet<Artifact> discoveredInputs =
        NestedSetBuilder.<Artifact>stableOrder().addTransitive(requiredModules).add(h1).build();
    Artifact out = createDerivedArtifact("out");
    AtomicInteger consumerAttempts = new AtomicInteger();
    SchedulingDependencyDiscoveringAction consumer =
        registerAction(
            new SchedulingDependencyDiscoveringAction(
                consumerAttempts::incrementAndGet,
                NestedSetBuilder.emptySet(Order.STABLE_ORDER),
                schedulingDeps,
                discoveredInputs,
                out));
    consumer.loseInputOnFirstExecute(m1);

    buildArtifacts(
        createBuilder(
            inMemoryCache, /* threadCount= */ 1, /* keepGoing= */ false, actionDepsRecorder),
        out);

    assertThat(m1Executions.get()).isEqualTo(2);
    assertThat(m2Executions.get()).isEqualTo(1);
    assertThat(consumerAttempts.get()).isEqualTo(2);
    ArtifactNestedSetKey requiredModulesKey = ArtifactNestedSetKey.create(requiredModules);
    assertThat(actionDeps.get(Artifact.key(out))).contains(requiredModulesKey);
    assertThat(actionDeps.get(Artifact.key(out))).doesNotContain(Artifact.key(m1));
    assertThat(rewoundKeys).contains(requiredModulesKey);
  }

  private Artifact createSourceFile(String name) throws IOException {
    Artifact artifact = createSourceArtifact(name);
    artifact.getPath().getParentDirectory().createDirectoryAndParents();
    FileSystemUtils.writeContentAsLatin1(artifact.getPath(), "initial");
    return artifact;
  }

  private void modifySourceFile(Artifact artifact) throws IOException {
    FileSystemUtils.writeContentAsLatin1(artifact.getPath(), "modified");
    differencer.invalidate(
        ImmutableList.of(
            FileStateValue.key(
                RootedPath.toRootedPath(
                    artifact.getRoot().getRoot(), artifact.getRootRelativePath()))));
  }

  /**
   * Like a C++ compilation without include scanning, discovers all its scheduling dependencies as
   * inputs, plus optionally an input that isn't a scheduling dependency.
   */
  private static final class SchedulingDependencyDiscoveringAction extends TestAction {
    private final NestedSet<Artifact> schedulingDependencies;
    private final NestedSet<Artifact> discoveredInputs;
    @Nullable private Artifact lostOnFirstExecute;
    private boolean alreadyLostInput = false;

    SchedulingDependencyDiscoveringAction(
        Runnable effect,
        NestedSet<Artifact> schedulingDependencies,
        @Nullable Artifact otherDiscoveredInput,
        Artifact output) {
      this(
          effect,
          NestedSetBuilder.emptySet(Order.STABLE_ORDER),
          schedulingDependencies,
          buildDiscoveredInputs(schedulingDependencies, otherDiscoveredInput),
          output);
    }

    SchedulingDependencyDiscoveringAction(
        Runnable effect,
        NestedSet<Artifact> mandatoryInputs,
        NestedSet<Artifact> schedulingDependencies,
        NestedSet<Artifact> discoveredInputs,
        Artifact output) {
      super(effect, mandatoryInputs, ImmutableSet.of(output));
      this.schedulingDependencies = schedulingDependencies;
      this.discoveredInputs = discoveredInputs;
    }

    void loseInputOnFirstExecute(Artifact input) {
      this.lostOnFirstExecute = input;
    }

    @Override
    public ActionResult execute(ActionExecutionContext actionExecutionContext)
        throws ActionExecutionException, InterruptedException {
      if (lostOnFirstExecute != null && !alreadyLostInput) {
        alreadyLostInput = true;
        try {
          effect.call();
        } catch (Exception e) {
          throw new IllegalStateException(e);
        }
        throw ActionExecutionException.fromExecException(
            new LostInputsExecException(ImmutableSetMultimap.of("deadbeef", lostOnFirstExecute)),
            this);
      }
      return super.execute(actionExecutionContext);
    }

    private static NestedSet<Artifact> buildDiscoveredInputs(
        NestedSet<Artifact> schedulingDependencies, @Nullable Artifact otherDiscoveredInput) {
      NestedSetBuilder<Artifact> discoveredInputs =
          NestedSetBuilder.<Artifact>stableOrder().addTransitive(schedulingDependencies);
      if (otherDiscoveredInput != null) {
        discoveredInputs.add(otherDiscoveredInput);
      }
      return discoveredInputs.build();
    }

    @Override
    protected void computeKey(
        ActionKeyContext actionKeyContext,
        @Nullable InputMetadataProvider inputMetadataProvider,
        Fingerprint fp) {
      super.computeKey(actionKeyContext, inputMetadataProvider, fp);
      for (Artifact dep : schedulingDependencies.toList()) {
        fp.addPath(dep.getExecPath());
      }
    }

    @Override
    public boolean discoversInputs() {
      return true;
    }

    @Override
    public NestedSet<Artifact> getSchedulingDependencies() {
      return schedulingDependencies;
    }

    @Override
    public Predicate<Artifact> getSchedulingDependencyClassifierAfterExecution() {
      return schedulingDependencies.toSet()::contains;
    }

    @Override
    public NestedSet<Artifact> getAllowedDerivedInputs() {
      return discoveredInputs;
    }

    @Override
    public NestedSet<Artifact> discoverInputs(ActionExecutionContext actionExecutionContext) {
      updateInputs(
          NestedSetBuilder.<Artifact>stableOrder()
              .addTransitive(getMandatoryInputs())
              .addTransitive(discoveredInputs)
              .build());
      return discoveredInputs;
    }
  }
}
