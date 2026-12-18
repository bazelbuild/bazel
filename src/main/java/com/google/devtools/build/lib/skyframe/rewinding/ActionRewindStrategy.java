// Copyright 2018 The Bazel Authors. All rights reserved.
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

package com.google.devtools.build.lib.skyframe.rewinding;

import static com.google.common.base.Preconditions.checkNotNull;
import static com.google.common.base.Preconditions.checkState;
import static com.google.common.collect.ImmutableList.toImmutableList;
import static java.util.Objects.requireNonNull;
import static java.util.stream.Collectors.joining;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.collect.ConcurrentHashMultiset;
import com.google.common.collect.HashMultimap;
import com.google.common.collect.ImmutableCollection;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.ImmutableSetMultimap;
import com.google.common.collect.Iterables;
import com.google.common.collect.Lists;
import com.google.common.collect.Maps;
import com.google.common.collect.Multiset;
import com.google.common.collect.SetMultimap;
import com.google.common.flogger.GoogleLogger;
import com.google.common.graph.MutableGraph;
import com.google.devtools.build.lib.actions.Action;
import com.google.devtools.build.lib.actions.ActionAnalysisMetadata;
import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.ActionLookupData;
import com.google.devtools.build.lib.actions.ActionLookupValue;
import com.google.devtools.build.lib.actions.ActionTemplate;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.Artifact.DerivedArtifact;
import com.google.devtools.build.lib.actions.Artifact.SourceArtifact;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.FileStateValue;
import com.google.devtools.build.lib.actions.FileValue;
import com.google.devtools.build.lib.actions.FilesetOutputSymlink;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.LostInputsActionExecutionException;
import com.google.devtools.build.lib.actions.RunfilesArtifactValue;
import com.google.devtools.build.lib.actions.RunfilesTree;
import com.google.devtools.build.lib.bugreport.BugReporter;
import com.google.devtools.build.lib.clock.BlazeClock;
import com.google.devtools.build.lib.cmdline.RepositoryName;
import com.google.devtools.build.lib.collect.nestedset.ArtifactNestedSetKey;
import com.google.devtools.build.lib.events.ExtendedEventHandler;
import com.google.devtools.build.lib.profiler.AutoProfiler;
import com.google.devtools.build.lib.profiler.ProfilerTask;
import com.google.devtools.build.lib.remote.common.LostInputsEvent;
import com.google.devtools.build.lib.rules.repository.RepositoryDirectoryValue;
import com.google.devtools.build.lib.server.FailureDetails.ActionRewinding;
import com.google.devtools.build.lib.server.FailureDetails.ActionRewinding.Code;
import com.google.devtools.build.lib.skyframe.ActionUtils;
import com.google.devtools.build.lib.skyframe.ArtifactFunction;
import com.google.devtools.build.lib.skyframe.ArtifactFunction.ArtifactDependencies;
import com.google.devtools.build.lib.skyframe.ArtifactFunction.DirectoryArtifactTraversalRequest;
import com.google.devtools.build.lib.skyframe.RecursiveFilesystemTraversalValue;
import com.google.devtools.build.lib.skyframe.RecursiveFilesystemTraversalValue.ResolvedFile;
import com.google.devtools.build.lib.skyframe.SkyframeActionExecutor;
import com.google.devtools.build.lib.skyframe.TopLevelActionLookupKeyWrapper;
import com.google.devtools.build.lib.skyframe.TraversalRequest;
import com.google.devtools.build.lib.skyframe.proto.ActionRewind.ActionDescription;
import com.google.devtools.build.lib.skyframe.proto.ActionRewind.ActionRewindEvent;
import com.google.devtools.build.lib.skyframe.proto.ActionRewind.LostInput;
import com.google.devtools.build.lib.skyframe.rewinding.ActionRewindException.FallbackToBuildRewindingException;
import com.google.devtools.build.lib.skyframe.rewinding.ActionRewindException.GenericActionRewindException;
import com.google.devtools.build.lib.skyframe.serialization.analysis.SkycacheReaderDepsProvider;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.RewindableRepoFileSystem;
import com.google.devtools.build.lib.vfs.RootedPath;
import com.google.devtools.build.skyframe.SkyFunction.Environment;
import com.google.devtools.build.skyframe.SkyFunction.Reset;
import com.google.devtools.build.skyframe.SkyKey;
import java.io.IOException;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Supplier;
import javax.annotation.Nullable;

/**
 * Given an action that failed to execute because of lost inputs which were generated by other
 * actions, finds the actions which generated them and the set of Skyframe nodes which must be
 * rewound in order to recreate the lost inputs.
 */
public final class ActionRewindStrategy {

  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();
  @VisibleForTesting static final int MAX_ACTION_REWIND_EVENTS = 5;
  private static final int MAX_LOST_INPUTS_RECORDED = 5;

  private final SkyframeActionExecutor skyframeActionExecutor;
  private final BugReporter bugReporter;
  // The file system that serves repository contents, which is either in use for all files or not at
  // all. Null if lost source files can't be recovered by rewinding repository fetches.
  @Nullable private final RewindableRepoFileSystem repoFileSystem;

  private Map<SkyKey, Multiset<LostInputRecord>> currentBuildLostInputRecords =
      new ConcurrentHashMap<>();
  private final AtomicInteger lostInputsCount = new AtomicInteger();
  private final AtomicInteger lostOutputsCount = new AtomicInteger();
  private final AtomicInteger sameActionLostInputsCount = new AtomicInteger();
  private final AtomicInteger sameTopLevelKeyLostOutputsCount = new AtomicInteger();

  private final List<ActionRewindEvent> rewindEventSamples =
      Collections.synchronizedList(new ArrayList<>(MAX_ACTION_REWIND_EVENTS));
  private final AtomicInteger rewindEventSampleCounter = new AtomicInteger();

  private final Supplier<SkycacheReaderDepsProvider> cachingDependenciesSupplier;

  public ActionRewindStrategy(
      SkyframeActionExecutor skyframeActionExecutor,
      BugReporter bugReporter,
      Supplier<SkycacheReaderDepsProvider> cachingDependenciesSupplier,
      @Nullable RewindableRepoFileSystem repoFileSystem) {
    this.skyframeActionExecutor = checkNotNull(skyframeActionExecutor);
    this.bugReporter = checkNotNull(bugReporter);
    this.cachingDependenciesSupplier = cachingDependenciesSupplier;
    this.repoFileSystem = repoFileSystem;
  }

  /** The result of rewind planning. */
  public static final class RewindPlanResult {
    @Nullable // null if there were missing dependencies
    private final Reset reset;

    private RewindPlanResult(@Nullable Reset reset) {
      this.reset = reset;
    }

    @Nullable
    public Reset toNullIfMissingDependenciesElseReset() {
      return reset;
    }
  }

  /**
   * Returns a {@link RewindPlanResult} specifying the Skyframe nodes to rewind to recreate the lost
   * inputs specified by {@code lostInputsException}.
   *
   * <p>If {@code #allowSkyframeRestarts} is true, the returned {@link RewindPlanResult} may return
   * null for {@link RewindPlanResult#toNullIfMissingDependenciesElseReset} if some dependencies are
   * not yet done. Otherwise, the returned {@link
   * RewindPlanResult#toNullIfMissingDependenciesElseReset} always returns a {@link Reset}.
   *
   * <p>Also prepares {@link SkyframeActionExecutor} for the rewind plan.
   *
   * <p>Lost outputs and their owning expansion artifacts are removed from {@code builtArtifacts},
   * as they should not be reported as built.
   *
   * @throws ActionRewindException if rewinding is disabled, or if any lost outputs have been seen
   *     by {@code failedKey} as lost before too many times
   */
  public RewindPlanResult prepareRewindPlanForLostTopLevelOutputs(
      TopLevelActionLookupKeyWrapper failedKey,
      Set<SkyKey> failedKeyDeps,
      ImmutableSetMultimap<String, ActionInput> lostOutputsByDigest,
      InputMetadataProvider metadataProvider,
      Set<Artifact> builtArtifacts,
      Environment env)
      throws ActionRewindException, InterruptedException {
    checkRewindingEnabled(lostOutputsByDigest, LostType.OUTPUT, env.getListener());

    ImmutableList<LostInputRecord> lostRecords = createLostInputRecords(lostOutputsByDigest);

    SetMultimap<ActionInput, Artifact> owners =
        calculateLostInputOwners(lostOutputsByDigest.values(), metadataProvider);

    for (ActionInput lostOutput : lostOutputsByDigest.values()) {
      builtArtifacts.remove(lostOutput);
      builtArtifacts.removeAll(owners.get(lostOutput));
    }

    ImmutableList.Builder<ActionAnalysisMetadata> depsToRewind = ImmutableList.builder();
    RewindPlanResult rewindPlanResult;
    try (var ignored =
        AutoProfiler.profiled(
            "Preparing rewind plan for %d lost outputs of %s"
                .formatted(lostRecords.size(), failedKey.actionLookupKey().getLabel()),
            ProfilerTask.ACTION_REWINDING)) {
      rewindPlanResult =
          prepareRewindPlan(
              failedKey,
              /* failedAction= */ null,
              failedKeyDeps,
              lostOutputsByDigest,
              owners,
              metadataProvider,
              env,
              depsToRewind);
    }
    Reset reset = rewindPlanResult.reset;
    if (reset == null) {
      // Skips steps that manipulate persistent state, structures retained by this class and
      // information tracked by SkyframeActionExecutor, if a restart is needed.
      //
      // This includes counting if an input has been lost too many times.
      return rewindPlanResult;
    }

    checkIfTopLevelOutputLostTooManyTimes(failedKey, lostRecords, lostOutputsByDigest);

    if (shouldRecordRewindEventSample()) {
      rewindEventSamples.add(createLostOutputRewindEvent(failedKey, reset, lostRecords));
    }

    for (ActionAnalysisMetadata dep : depsToRewind.build()) {
      skyframeActionExecutor.prepareDepForRewinding(failedKey, dep);
    }

    return rewindPlanResult;
  }

  /**
   * Returns a {@link RewindPlanResult} specifying the Skyframe nodes to rewind to recreate the lost
   * inputs specified by {@code lostInputsException}.
   *
   * <p>If {@code #allowSkyframeRestarts} is true, the returned {@link RewindPlanResult} may return
   * null for {@link RewindPlanResult#toNullIfMissingDependenciesElseReset} if some dependencies are
   * not yet done. Otherwise, the returned {@link
   * RewindPlanResult#toNullIfMissingDependenciesElseReset} always returns a {@link Reset}.
   *
   * <p>Also prepares {@link SkyframeActionExecutor} for the rewind plan and emits an {@link
   * ActionRewoundEvent} if necessary.
   *
   * @throws ActionRewindException if rewinding is disabled, or if any lost inputs have been seen by
   *     {@code failedKey} as lost before too many times
   */
  public RewindPlanResult prepareRewindPlanForLostInputs(
      ActionLookupData failedKey,
      Action failedAction,
      Set<SkyKey> failedActionDeps,
      LostInputsActionExecutionException e,
      InputMetadataProvider metadataProvider,
      Environment env,
      long actionStartTimeNanos)
      throws ActionRewindException, InterruptedException {
    ImmutableSetMultimap<String, ActionInput> lostInputsByDigest = e.getLostInputs();
    checkRewindingEnabled(lostInputsByDigest, LostType.INPUT, env.getListener());

    ImmutableList<LostInputRecord> lostInputRecords = createLostInputRecords(lostInputsByDigest);

    SetMultimap<ActionInput, Artifact> owners =
        calculateLostInputOwners(lostInputsByDigest.values(), metadataProvider);

    ImmutableList.Builder<ActionAnalysisMetadata> depsToRewind = ImmutableList.builder();
    RewindPlanResult rewindPlanResult;
    try (var ignored =
        AutoProfiler.profiled(
            "Preparing rewind plan for %d lost inputs of %s"
                .formatted(lostInputRecords.size(), failedAction.prettyPrint()),
            ProfilerTask.ACTION_REWINDING)) {
      rewindPlanResult =
          prepareRewindPlan(
              failedKey,
              failedAction,
              failedActionDeps,
              lostInputsByDigest,
              owners,
              metadataProvider,
              env,
              depsToRewind);
    }
    Reset rewindPlan = rewindPlanResult.reset;
    if (rewindPlan == null) {
      // Skips steps that manipulate persistent state, structures retained by this class and
      // information tracked by SkyframeActionExecutor, if a restart is needed.
      //
      // This includes counting if an input has been lost too many times.
      return rewindPlanResult;
    }

    checkIfActionLostInputTooManyTimes(
        failedKey, failedAction, lostInputRecords, lostInputsByDigest);

    if (shouldRecordRewindEventSample()) {
      rewindEventSamples.add(
          createLostInputRewindEvent(failedAction, rewindPlan, lostInputRecords));
    }

    if (e.isActionStartedEventAlreadyEmitted()) {
      env.getListener()
          .post(new ActionRewoundEvent(actionStartTimeNanos, BlazeClock.nanoTime(), failedAction));
    }
    skyframeActionExecutor.prepareForRewinding(
        failedKey,
        failedAction,
        depsToRewind.build(),
        /* lostOwnOutputs= */ lostInputsByDigest.values().stream()
            .anyMatch(lostInput -> isOutputOf(failedKey, lostInput)));

    return rewindPlanResult;
  }

  private enum LostType {
    INPUT("inputs", Code.LOST_INPUT_REWINDING_DISABLED),
    OUTPUT("outputs", Code.LOST_OUTPUT_REWINDING_DISABLED);

    private final String description;
    private final Code codeWhenDisabled;

    LostType(String description, Code codeWhenDisabled) {
      this.description = description;
      this.codeWhenDisabled = codeWhenDisabled;
    }
  }

  private void checkRewindingEnabled(
      ImmutableSetMultimap<String, ActionInput> lostArtifacts,
      LostType lostType,
      ExtendedEventHandler listener)
      throws ActionRewindException {
    if (skyframeActionExecutor.rewindingEnabled()) {
      // Action rewinding takes precedence over whole-invocation retries when both are enabled.
      // Remote execution skips cache lookup for rewound actions without tracking lost digests.
      // Other transient cache errors, including evicted repository files read during loading,
      // can still trigger invocation retries in BlazeCommandDispatcher without passing here.
      return;
    }
    if (skyframeActionExecutor.invocationRetriesEnabled()) {
      // Bazel's (but not Blaze's) remote implementation needs to learn about lost digests so that
      // the retried invocation doesn't accept the same stale action result.
      listener.post(new LostInputsEvent(lostArtifacts.keySet()));
      // When action rewinding is disabled, recover by retrying the invocation in
      // BlazeCommandDispatcher instead.
      throw new FallbackToBuildRewindingException(
          lostArtifacts.entries().stream()
              .limit(MAX_LOST_INPUTS_RECORDED)
              .map(lost -> "%s (%s)".formatted(prettyPrint(lost.getValue()), lost.getKey()))
              .collect(
                  joining(
                      ", ",
                      "Lost %s no longer available remotely: ".formatted(lostType.description),
                      "")));
    }
    throw new GenericActionRewindException(
        "Unexpected lost %s (pass --rewind_lost_inputs to enable recovery): %s"
            .formatted(lostType.description, prettyPrint(lostArtifacts.values())),
        lostType.codeWhenDisabled);
  }

  private RewindPlanResult prepareRewindPlan(
      SkyKey failedKey,
      @Nullable Action failedAction,
      Set<SkyKey> failedKeyDeps,
      ImmutableSetMultimap<String, ActionInput> lostInputsByDigest,
      SetMultimap<ActionInput, Artifact> owners,
      InputMetadataProvider metadataProvider,
      Environment env,
      ImmutableList.Builder<ActionAnalysisMetadata> depsToRewind)
      throws ActionRewindException, InterruptedException {
    ImmutableList<ActionInput> lostInputs = lostInputsByDigest.values().asList();

    Set<ActionInput> lostInputsAndTransitiveOwners = new HashSet<>(lostInputs);
    lostInputsAndTransitiveOwners.addAll(owners.values());

    ImmutableSet<PathFragment> lostResolvedPaths =
        lostResolvedPathsOf(lostInputs, metadataProvider);

    // This graph tracks which Skyframe nodes must be rewound and the dependency relationships
    // between them.
    MutableGraph<SkyKey> rewindGraph = Reset.newRewindGraphFor(failedKey);

    // An output of the failed action itself may have been lost after the action created it, e.g.
    // while it was downloaded. Rerunning the action, which rewinding does in any case and without
    // reusing cached results, recreates it unless the action propagates its inputs without reading
    // them, e.g. by symlinking to them: then the loss is really that of its inputs, which are
    // rewound below.
    ImmutableList<ActionInput> lostInputsOfDeps =
        lostInputs.stream()
            .filter(lostInput -> !isOutputOf(failedKey, lostInput))
            .collect(toImmutableList());
    boolean lostOwnOutputs = lostInputsOfDeps.size() < lostInputs.size();

    LostInputOwningDirectDeps lostInputOwningDirectDeps =
        getLostInputOwningDirectDeps(failedKey, failedKeyDeps, lostInputsOfDeps, owners);
    ImmutableSet<DerivedArtifact> lostArtifacts = lostInputOwningDirectDeps.derivedArtifacts();

    // Additional nested sets we may need to invalidate that are the dependencies of an
    // insensitively propagating action, associated with the key that depends on them.
    SetMultimap<ActionAndLookupData, ArtifactNestedSetKey> nestedSetsForPropagatingActions =
        HashMultimap.create();

    boolean missingDependencies = false;
    for (DerivedArtifact lostArtifact : lostArtifacts) {
      Map<ActionLookupData, ActionAnalysisMetadata> actionMap =
          getActionsForLostArtifact(lostArtifact, env, lostInputsAndTransitiveOwners);
      if (actionMap == null) {
        // Some deps of the artifact are not done. If allowSkyframeRestarts() is false, another
        // rewind must be in-flight, and there is no need to rewind the shared deps twice.
        //
        // TODO: b/420979437 - clearly document the scenario above.
        missingDependencies = true;
        continue;
      }
      ImmutableList<ActionAndLookupDataOrTemplate> newlyVisitedActions =
          addArtifactDepsAndGetNewlyVisitedActions(rewindGraph, lostArtifact, actionMap);

      // Note that Artifact.key(lostArtifact) must be rewound. We do this after
      // addArtifactDepsAndGetNewlyVisitedActions so that it can track if actions are already known
      // to be in the graph. It is possible that the Artifact.key() is not actually a direct dep of
      // the action if it is below an ArtifactNestedSetKey, but this edge is benign since it's
      // always a transitive dep.
      rewindGraph.putEdge(failedKey, Artifact.key(lostArtifact));
      depsToRewind.addAll(actionAnalysisMetadatas(newlyVisitedActions));

      switch (checkActions(
          newlyVisitedActions,
          env,
          rewindGraph,
          depsToRewind,
          nestedSetsForPropagatingActions,
          lostInputsAndTransitiveOwners,
          lostResolvedPaths)) {
        case SUCCESS:
          break;
        case MISSING_DEPENDENCIES:
          missingDependencies = true;
          break;
      }
    }

    if (lostOwnOutputs && failedAction != null) {
      switch (checkActions(
          ImmutableList.of(new ActionAndLookupData((ActionLookupData) failedKey, failedAction)),
          env,
          rewindGraph,
          depsToRewind,
          nestedSetsForPropagatingActions,
          lostInputsAndTransitiveOwners,
          lostResolvedPaths)) {
        case SUCCESS:
          break;
        case MISSING_DEPENDENCIES:
          missingDependencies = true;
          break;
      }
    }

    for (SourceArtifact lostSource : lostInputOwningDirectDeps.sourceArtifacts()) {
      // Note that Artifact.key(lostSource) is lostSource itself. As for derived artifacts, it is
      // possible that it is not actually a direct dep of the action if it is below an
      // ArtifactNestedSetKey, but this edge is benign since it's always a transitive dep.
      rewindGraph.putEdge(failedKey, lostSource);
      FileValue file = fileValueOf(lostSource, env);
      if (file == null) {
        missingDependencies = true;
      } else if (file.isDirectory()) {
        if (!rewindLostFilesBelowDirectory(rewindGraph, lostSource, file, env)) {
          missingDependencies = true;
        }
      } else if (!rewindLostSourceFile(rewindGraph, lostSource, file)) {
        throw new GenericActionRewindException(
            "lost input %s is not a file in an external repository and can't be recovered"
                .formatted(lostSource.getExecPathString()),
            ActionRewinding.Code.LOST_INPUT_IS_SOURCE);
      }
      // Aggregation artifacts (e.g. runfiles trees) containing the lost source artifact cache its
      // metadata, so their rewound nodes must be re-evaluated after the source artifact.
      for (Artifact owner : owners.get(lostSource)) {
        SkyKey ownerKey = Artifact.key(owner);
        if (rewindGraph.nodes().contains(ownerKey)) {
          rewindGraph.putEdge(ownerKey, lostSource);
        }
      }
    }

    // The default behavior, when allowSkyframeRestarts() is false, ignores missing dependencies.
    //
    // TODO: b/420979437 - clearly document why this is okay
    if (missingDependencies && allowSkyframeRestarts()) {
      // When this is reached, the calling SkyFunction will request a restart. It's possible that
      // the restarted SkyFunction won't observe a missing input and instead succeed without
      // rewinding. Then, the resulting deps could include transitive deps that aren't usually
      // present for that function.
      //
      // TODO: b/399637310 - consider using SkyKeyComputeState to avoid this.
      return new RewindPlanResult(/* reset= */ null);
    }

    Set<ArtifactNestedSetKey> seenNestedSets = new HashSet<>();

    for (var entry : nestedSetsForPropagatingActions.entries()) {
      ActionAndLookupData root = entry.getKey();
      ActionLookupData rootKey = root.lookupData();
      ArtifactNestedSetKey nestedSetKey = entry.getValue();

      // The only non-aggregator action that propagates insensitively and has a non-flat nested set
      // of inputs is a SymlinkTreeAction on Windows, where it takes all runfiles as inputs.
      // Encountering it here would require its only output, the runfiles manifest, to be lost, but
      // the action always runs locally. If this ever changes, we would require separate accounting
      // of which nested sets have been visited.
      checkState(
          root.actionAnalysisMetadata().isAggregator(),
          "Unexpected non-aggregator %s while preparing rewind plan for %s",
          rootKey,
          failedKey);

      // We only add the paths within the nested set that transitively lead to a lost artifact. This
      // prevents unnecessarily dirtying all inputs within the nested set.
      ArtifactNestedSetKey.addNestedSetPathsToRewindGraph(
          rewindGraph, rootKey, nestedSetKey, lostInputsAndTransitiveOwners, seenNestedSets);
    }

    // This needs to be done after the loop above because addArtifactDepsAndGetNewlyVisitedActions
    // short-circuits when a node is already in the rewind graph.
    ArtifactNestedSetKey.addNestedSetPathsToRewindGraph(
        rewindGraph,
        failedKey,
        failedKeyDeps,
        ImmutableSet.<Artifact>builder()
            .addAll(lostArtifacts)
            .addAll(lostInputOwningDirectDeps.sourceArtifacts())
            .build());

    return new RewindPlanResult(Reset.of(rewindGraph));
  }

  /**
   * Creates a {@link Reset} to recover from undone indirect inputs that are unavailable due to
   * unsuccessful rewinding.
   *
   * <p>Undone direct dependencies are handled by Skyframe (see {@link
   * com.google.devtools.build.skyframe.SkyFunctionEnvironment.UndonePreviouslyRequestedDeps}). This
   * method only exists for artifacts whose {@link Artifact#key} is <em>not</em> a direct dependency
   * of {@code failedKey} because the artifact is behind an {@link ArtifactNestedSetKey}.
   *
   * <p>Used when an indirect dependency {@link Artifact#key} was rewound and completed with an
   * error, but intermediate nested set nodes were never rewound, resulting in an inconsistent state
   * where successful nodes depend on a node in error.
   *
   * <p>The returned {@link Reset} contains the {@link Artifact#key}, but that is expected to
   * already be in error, and attempting to rewind an error is no-op.
   */
  public Reset patchNestedSetGraphToPropagateError(
      ActionLookupData failedKey,
      Action failedAction,
      ImmutableSet<Artifact> undoneInputs,
      ImmutableSet<SkyKey> failedActionDeps) {
    checkState(
        skyframeActionExecutor.rewindingEnabled(), "Unexpected undone inputs: %s", undoneInputs);
    MutableGraph<SkyKey> rewindGraph = Reset.newRewindGraphFor(failedKey);
    ArtifactNestedSetKey.addNestedSetPathsToRewindGraph(
        rewindGraph, failedKey, failedActionDeps, undoneInputs);
    for (Artifact input : undoneInputs) {
      checkState(
          rewindGraph.nodes().contains(Artifact.key(input)),
          "Cannot find input %s under any nested set deps of %s",
          input,
          failedKey);
    }

    // An undone input may be observed either during input checking (before attempting action
    // execution) or during lost input handling (after attempting action execution). In the latter
    // case, it is necessary to obsolete the ActionExecutionState so that after rewinding, we will
    // check inputs again and discover the propagated exception. This call is a no-op in the former
    // case, since there is no ActionExecutionState to obsolete.
    skyframeActionExecutor.prepareForRewinding(
        failedKey,
        failedAction,
        /* depsToRewind= */ ImmutableList.of(),
        /* lostOwnOutputs= */ false);

    return Reset.of(rewindGraph);
  }

  /**
   * Logs the first N action rewind events and clears the history of failed actions' lost inputs and
   * rewind plans.
   */
  public void reset(ExtendedEventHandler eventHandler) {
    PostableActionRewindingStats rewindingStats =
        new PostableActionRewindingStats(
            /* lostInputsCount= */ lostInputsCount.getAndSet(0),
            /* lostOutputsCount= */ lostOutputsCount.getAndSet(0),
            /* rewoundActionCount= */ skyframeActionExecutor.getRewoundActionCount(),
            /* sameActionLostInputsCount= */ sameActionLostInputsCount.getAndSet(0),
            /* sameTopLevelKeyLostOutputsCount= */ sameTopLevelKeyLostOutputsCount.getAndSet(0),
            /* actionRewindEvents= */ ImmutableList.copyOf(rewindEventSamples));
    eventHandler.post(rewindingStats);
    currentBuildLostInputRecords = new ConcurrentHashMap<>();
    rewindEventSamples.clear();
    rewindEventSampleCounter.set(0);
  }

  private void checkIfTopLevelOutputLostTooManyTimes(
      TopLevelActionLookupKeyWrapper failedKey,
      ImmutableList<LostInputRecord> currentAttemptLostOutputRecords,
      ImmutableSetMultimap<String, ActionInput> lostOutputsByDigest)
      throws ActionRewindException {
    lostOutputsCount.addAndGet(currentAttemptLostOutputRecords.size());

    Multiset<LostInputRecord> historyForThisTopLevelKey =
        currentBuildLostInputRecords.computeIfAbsent(
            failedKey, k -> ConcurrentHashMultiset.create());
    if (!historyForThisTopLevelKey.isEmpty()) {
      sameTopLevelKeyLostOutputsCount.incrementAndGet();
    }

    for (LostInputRecord lostInputRecord : currentAttemptLostOutputRecords) {
      String digest = lostInputRecord.lostInputDigest();
      int losses = historyForThisTopLevelKey.add(lostInputRecord, /* occurrences= */ 1) + 1;
      if (losses > skyframeActionExecutor.maxRepeatedLostInputs()) {
        ActionInput lostOutput =
            Iterables.find(
                lostOutputsByDigest.get(digest),
                lost -> lost.getExecPathString().equals(lostInputRecord.lostInputPath));
        ActionRewindException e =
            new GenericActionRewindException(
                String.format(
                    "Lost output %s (digest %s), and rewinding was ineffective after %d attempts.",
                    prettyPrint(lostOutput),
                    digest,
                    skyframeActionExecutor.maxRepeatedLostInputs()),
                ActionRewinding.Code.LOST_OUTPUT_TOO_MANY_TIMES);
        bugReporter.sendBugReport(e);
        throw e;
      } else if (losses > 1) {
        logger.atWarning().log(
            "Lost output again (losses=%s, output=%s, digest=%s, failedKey=%s)",
            losses, lostOutputsByDigest.get(digest), digest, failedKey);
      }
    }
  }

  private static String prettyPrint(Collection<ActionInput> inputs) {
    return inputs.stream().map(ActionRewindStrategy::prettyPrint).collect(joining(","));
  }

  private static String prettyPrint(ActionInput input) {
    return input instanceof Artifact a ? a.prettyPrint() : input.getExecPathString();
  }

  /**
   * Checks if the action identified by {@code failedKey} has lost any of the inputs in {@code
   * currentAttemptLostInputRecords} too many times.
   *
   * @throws ActionRewindException if any lost input has been seen by {@code failedKey} as lost
   *     before too many times
   */
  private void checkIfActionLostInputTooManyTimes(
      ActionLookupData failedKey,
      Action failedAction,
      ImmutableList<LostInputRecord> currentAttemptLostInputRecords,
      ImmutableSetMultimap<String, ActionInput> lostInputsByDigest)
      throws ActionRewindException {
    lostInputsCount.addAndGet(currentAttemptLostInputRecords.size());

    Multiset<LostInputRecord> historyForThisAction =
        currentBuildLostInputRecords.computeIfAbsent(
            failedKey, k -> ConcurrentHashMultiset.create());
    if (!historyForThisAction.isEmpty()) {
      sameActionLostInputsCount.incrementAndGet();
    }

    for (LostInputRecord lostInputRecord : currentAttemptLostInputRecords) {
      // The same action losing the same input more than once is unexpected [*]. The action should
      // have waited until the depended-on action which generates the lost input is (re)run before
      // trying again.
      //
      // Note that we could enforce a stronger check: if action A, which depends on an input N
      // previously detected as lost (by any action, not just A), discovers that N is still lost,
      // and action A started after the re-evaluation of N's generating action, then something has
      // gone wrong. Administering that check would be more complex (e.g., the start/completion
      // times of actions would need tracking), so we punt on it for now.
      //
      // [*], TODO(b/123993876): To mitigate a race condition (believed to be) caused by
      // non-topological Skyframe dirtying of depended-on nodes, this check fails the build only if
      // the same input is repeatedly lost.
      String digest = lostInputRecord.lostInputDigest();
      int losses = historyForThisAction.add(lostInputRecord, /* occurrences= */ 1) + 1;
      if (losses > skyframeActionExecutor.maxRepeatedLostInputs()) {
        // This ensures coalesced shared actions aren't orphaned.
        skyframeActionExecutor.prepareForRewinding(
            failedKey,
            failedAction,
            /* depsToRewind= */ ImmutableList.of(),
            /* lostOwnOutputs= */ false);
        ActionInput lostInput =
            Iterables.find(
                lostInputsByDigest.get(digest),
                lost -> lost.getExecPathString().equals(lostInputRecord.lostInputPath));
        String message =
            String.format(
                "lost input too many times (#%s) for the same action. lostInput: %s, "
                    + "lostInput digest: %s, failedAction: %.10000s",
                losses, lostInput, digest, failedAction);
        ActionRewindException e =
            new GenericActionRewindException(
                message, ActionRewinding.Code.LOST_INPUT_TOO_MANY_TIMES);
        bugReporter.sendBugReport(e);
        throw e;
      } else if (losses > 1) {
        logger.atInfo().log(
            "lost input again (#%s) for the same action. lostInput: %s, "
                + "lostInput digest: %s, failedAction: %.10000s",
            losses, lostInputsByDigest.get(digest), digest, failedAction);
      }
    }
  }

  private static ImmutableList<LostInputRecord> createLostInputRecords(
      ImmutableSetMultimap<String, ActionInput> lostInputsByDigest) {
    return lostInputsByDigest.entries().stream()
        .map(e -> new LostInputRecord(e.getKey(), e.getValue().getExecPathString()))
        .collect(toImmutableList());
  }

  /**
   * Calculates the aggregation artifacts (tree artifacts, filesets, runfiles) that own {@code
   * lostInputs}.
   */
  private static SetMultimap<ActionInput, Artifact> calculateLostInputOwners(
      ImmutableCollection<ActionInput> lostInputs, InputMetadataProvider inputArtifactData) {
    Set<ActionInput> lostInputsAndOwners = new HashSet<>();
    SetMultimap<ActionInput, Artifact> owners = HashMultimap.create();
    for (ActionInput lostInput : lostInputs) {
      lostInputsAndOwners.add(lostInput);
      if (lostInput instanceof Artifact artifact && artifact.hasParent()) {
        lostInputsAndOwners.add(artifact.getParent());
        owners.put(artifact, artifact.getParent());
      }
    }

    inputArtifactData
        .getFilesets()
        .forEach(
            (fileset, outputTree) -> {
              for (FilesetOutputSymlink link : outputTree.symlinks()) {
                if (lostInputsAndOwners.contains(link.target())) {
                  lostInputsAndOwners.add(fileset);
                  owners.put(link.target(), fileset);
                }
              }
            });

    // Runfiles trees may contain tree artifacts and filesets, but not vice versa. Runfiles are
    // processed last to ensure that any lost input owning tree artifacts and filesets are already
    // in lostInputsAndOwners.
    for (RunfilesTree runfilesTree : inputArtifactData.getRunfilesTrees()) {
      Artifact runfilesArtifact = (Artifact) inputArtifactData.getInput(runfilesTree.getExecPath());
      checkState(runfilesArtifact.isRunfilesTree(), runfilesArtifact);

      RunfilesArtifactValue runfilesValue = inputArtifactData.getRunfilesMetadata(runfilesArtifact);
      for (Artifact artifact : runfilesValue.getAllArtifacts()) {
        if (lostInputsAndOwners.contains(artifact)) {
          owners.put(artifact, runfilesArtifact);
        }
      }
    }

    return owners;
  }

  private record LostInputOwningDirectDeps(
      ImmutableSet<DerivedArtifact> derivedArtifacts,
      ImmutableSet<SourceArtifact> sourceArtifacts) {}

  private LostInputOwningDirectDeps getLostInputOwningDirectDeps(
      SkyKey failedKey,
      Set<SkyKey> failedKeyDeps,
      ImmutableList<ActionInput> lostInputs,
      SetMultimap<ActionInput, Artifact> owners) {
    // Not all input artifacts' keys are direct deps - they may be below an ArtifactNestedSetKey.
    // Expand all ArtifactNestedSetKey deps to get a flat set with all input artifact keys.
    Set<SkyKey> expandedDeps = new HashSet<>();
    for (SkyKey dep : failedKeyDeps) {
      if (dep instanceof ArtifactNestedSetKey nestedSetDep) {
        expandedDeps.addAll(Artifact.keys(nestedSetDep.expandToArtifacts()));
      } else {
        expandedDeps.add(dep);
      }
    }

    Set<DerivedArtifact> lostInputOwningDirectDeps = new HashSet<>();
    Set<SourceArtifact> sourceArtifacts = new HashSet<>();
    for (ActionInput lostInput : lostInputs) {
      boolean foundLostInputDepOwner = false;

      Set<Artifact> directOwners = owners.get(lostInput);
      for (Artifact directOwner : directOwners) {
        checkDerived(directOwner);

        // Rewinding must invalidate all Skyframe paths from the failed action to the action which
        // generates the lost input. Intermediate nodes not on the shortest path to that action may
        // have values that depend on the output of that action. If these intermediate nodes are not
        // invalidated, then their values may become stale. Therefore, this method collects not only
        // the first action dep associated with the lost input, but all of them.

        Set<Artifact> transitiveOwners = owners.get(directOwner);
        for (Artifact transitiveOwner : transitiveOwners) {
          checkDerived(transitiveOwner);

          if (expandedDeps.contains(Artifact.key(transitiveOwner))) {
            // The lost input is included in an aggregation artifact (e.g. a tree artifact or
            // fileset) that is included by an aggregation artifact (e.g. a runfiles tree) that the
            // action directly depends on.
            lostInputOwningDirectDeps.add((DerivedArtifact) transitiveOwner);
            foundLostInputDepOwner = true;
          }
        }

        if (expandedDeps.contains(Artifact.key(directOwner))) {
          // The lost input is included in an aggregation artifact (e.g. a tree artifact, fileset,
          // or runfiles tree) that the action directly depends on.
          lostInputOwningDirectDeps.add((DerivedArtifact) directOwner);
          foundLostInputDepOwner = true;
        }
      }

      if (lostInput instanceof SourceArtifact sourceArtifact) {
        // Unlike a derived artifact, a lost source artifact is rewound even if an aggregation
        // artifact owning it is a direct dep: rewinding that aggregation alone would recompute it
        // from the very file that is gone.
        if (repoFileSystem != null
            && (foundLostInputDepOwner || expandedDeps.contains(Artifact.key(sourceArtifact)))) {
          sourceArtifacts.add(sourceArtifact);
          foundLostInputDepOwner = true;
        }
      } else if (lostInput instanceof Artifact artifact
          && expandedDeps.contains(Artifact.key(artifact))) {
        checkDerived(artifact);

        lostInputOwningDirectDeps.add((DerivedArtifact) lostInput);
        foundLostInputDepOwner = true;
      }

      if (!foundLostInputDepOwner) {
        // Rewinding can't do anything about a lost input that can't be associated with a direct dep
        // of the failed action. In this case, try resetting the failed action (and no other deps)
        // just in case that helps. If it does not help, then eventually the action will fail in
        // checkIfActionLostInputTooManyTimes.
        bugReporter.sendNonFatalBugReport(
            new IllegalStateException(
                String.format(
                    "Lost input not a dep of the failed action and can't be associated with such"
                        + " a dep. lostInput: %s, owners: %s, failedKey: %s",
                    lostInput, owners, failedKey)));
      }
    }
    return new LostInputOwningDirectDeps(
        ImmutableSet.copyOf(lostInputOwningDirectDeps), ImmutableSet.copyOf(sourceArtifacts));
  }

  private static void checkDerived(Artifact artifact) {
    checkState(!artifact.isSourceArtifact(), "Unexpected source artifact: %s", artifact);
  }

  private static boolean isOutputOf(SkyKey actionKey, ActionInput input) {
    return input instanceof DerivedArtifact artifact
        && artifact.hasKnownGeneratingAction()
        && artifact.getGeneratingActionKey().equals(actionKey);
  }

  /**
   * Returns the file node of the given source artifact, which every action reading it depends on,
   * or null if another rewind is already rebuilding it.
   */
  @Nullable
  private static FileValue fileValueOf(SourceArtifact source, Environment env)
      throws InterruptedException {
    return (FileValue) env.getValue(FileValue.key(source.getRootedPath()));
  }

  /**
   * Marks the file that the given lost source artifact resolves to as lost in the repository file
   * system and adds the chain of Skyframe nodes that must be rewound to recover it. Returns whether
   * the file can be recovered this way, which requires it to lie in a repository.
   *
   * <p>The file can lie in a different repository than the artifact, which may be a symlink into
   * another repository whose contents are served from the remote repo contents cache.
   */
  private boolean rewindLostSourceFile(
      MutableGraph<SkyKey> rewindGraph, SourceArtifact lostSource, FileValue file) {
    RootedPath rootedPath = lostSource.getRootedPath();
    // FileFunction stats the resolved path, which can also have a different root after following
    // an ancestor symlink. Rewinding the lexical FileState would leave remote metadata cached.
    RootedPath realRootedPath = file.realRootedPath(rootedPath);
    PathFragment realPath = realRootedPath.asPath().asFragment();
    if (!repoFileSystem.isRepoPath(realPath)) {
      return false;
    }
    RepositoryName repo = repoFileSystem.repoContaining(realPath);
    repoFileSystem.markLostRepoFile(repo);
    addRepoFetchChain(rewindGraph, lostSource, rootedPath, realRootedPath, repo);
    return true;
  }

  /**
   * Adds the chains of Skyframe nodes that must be rewound to recover the files below the given
   * source directory that have been lost. Returns false if a dependency is missing.
   *
   * <p>The files can lie in other repositories than the directory, which may contain symlinks.
   */
  private boolean rewindLostFilesBelowDirectory(
      MutableGraph<SkyKey> rewindGraph, SourceArtifact directory, FileValue file, Environment env)
      throws InterruptedException {
    Set<RepositoryName> rewoundRepos = new HashSet<>();
    RootedPath directoryPath = directory.getRootedPath();
    RootedPath realDirectoryPath = file.realRootedPath(directoryPath);
    RepositoryName directoryRepo = getContainingRepoWithLostFiles(realDirectoryPath);
    if (directoryRepo != null) {
      rewoundRepos.add(directoryRepo);
      addRepoFetchChain(rewindGraph, directory, directoryPath, realDirectoryPath, directoryRepo);
    }

    TraversalRequest directoryRequest =
        DirectoryArtifactTraversalRequest.forSourceDirectory(directory);
    var traversal = (RecursiveFilesystemTraversalValue) env.getValue(directoryRequest);
    if (traversal == null) {
      return false;
    }
    for (ResolvedFile resolvedFile : traversal.getTransitiveFiles().toList()) {
      RootedPath target = resolvedFile.getResolvedSymlinkTarget();
      if (target == null) {
        // Only symlinks lead into other repos.
        continue;
      }
      RepositoryName repo = getContainingRepoWithLostFiles(target);
      // Fetching a repo restores all of its files, so it suffices to rewind one path to it.
      if (repo == null || !rewoundRepos.add(repo)) {
        continue;
      }
      // Regular files are the only entries that don't have a traversal of their own, so there is
      // one for the symlink and for every directory above it.
      rewindGraph.putEdge(directory, directoryRequest);
      TraversalRequest request = directoryRequest;
      RootedPath symlink = resolvedFile.getPath();
      for (String segment :
          symlink
              .getRootRelativePath()
              .relativeTo(directoryPath.getRootRelativePath())
              .segments()) {
        TraversalRequest childRequest = request.forChildEntry(segment);
        rewindGraph.putEdge(request, childRequest);
        request = childRequest;
      }
      addRepoFetchChain(rewindGraph, request, symlink, target, repo);
    }
    return true;
  }

  /** Returns the repository that contains the given path if it has lost files, otherwise null. */
  @Nullable
  private RepositoryName getContainingRepoWithLostFiles(RootedPath rootedPath) {
    PathFragment path = rootedPath.asPath().asFragment();
    if (!repoFileSystem.isRepoPath(path)) {
      return null;
    }
    RepositoryName repo = repoFileSystem.repoContaining(path);
    return repoFileSystem.hasLostFiles(repo) ? repo : null;
  }

  /**
   * Adds the chain of Skyframe nodes through which a node that depends on the file at the given
   * path depends on the fetch of the repository that the file resolves into.
   */
  private static void addRepoFetchChain(
      MutableGraph<SkyKey> rewindGraph,
      SkyKey parent,
      RootedPath rootedPath,
      RootedPath realRootedPath,
      RepositoryName repo) {
    SkyKey fileKey = FileValue.key(rootedPath);
    SkyKey fileStateKey = FileStateValue.key(realRootedPath);
    rewindGraph.putEdge(parent, fileKey);
    rewindGraph.putEdge(fileKey, fileStateKey);
    rewindGraph.putEdge(fileStateKey, RepositoryDirectoryValue.key(repo));
  }

  /**
   * Returns the paths that the given lost inputs resolve to: a derived artifact may have been
   * materialized as a symlink to a source file, e.g. by a symlink action (see {@link
   * FileArtifactValue#getResolvedPath}), and is then reported lost because the contents of that
   * file are gone. Empty if lost source files can't be recovered at all.
   *
   * <p>The metadata of an input that is first read during input discovery, e.g. a generated header
   * found by include scanning, is not available here, so such an input is rewound without the
   * source file it resolves to.
   */
  private ImmutableSet<PathFragment> lostResolvedPathsOf(
      ImmutableCollection<ActionInput> lostInputs, InputMetadataProvider metadataProvider) {
    if (repoFileSystem == null) {
      return ImmutableSet.of();
    }
    ImmutableSet.Builder<PathFragment> resolvedPaths = ImmutableSet.builder();
    for (ActionInput lostInput : lostInputs) {
      if (!(lostInput instanceof DerivedArtifact)) {
        continue;
      }
      FileArtifactValue metadata;
      try {
        metadata = metadataProvider.getInputMetadata(lostInput);
      } catch (IOException e) {
        // The metadata of a lost input has just been read to report the loss.
        throw new IllegalStateException(e);
      }
      PathFragment resolvedPath = metadata != null ? metadata.getResolvedPath() : null;
      if (resolvedPath != null) {
        resolvedPaths.add(resolvedPath);
      }
    }
    return resolvedPaths.build();
  }

  private enum CheckActionsStatus {
    MISSING_DEPENDENCIES,
    SUCCESS
  }

  /**
   * Looks at each action in {@code actionsToCheck} and determines whether additional artifacts or
   * actions need to be rewound. If this finds more actions to rewind, those actions are recursively
   * checked too.
   */
  private CheckActionsStatus checkActions(
      ImmutableList<ActionAndLookupDataOrTemplate> actionsToCheck,
      Environment env,
      MutableGraph<SkyKey> rewindGraph,
      ImmutableList.Builder<ActionAnalysisMetadata> depsToRewind,
      SetMultimap<ActionAndLookupData, ArtifactNestedSetKey> nestedSetDeps,
      Set<ActionInput> lostInputsAndTransitiveOwners,
      ImmutableSet<PathFragment> lostResolvedPaths)
      throws InterruptedException {
    boolean missingDependencies = false;
    var uncheckedActions = new ArrayDeque<ActionAndLookupData>(actionsToCheck.size());
    filterActionAndLookupDataTo(actionsToCheck, uncheckedActions);
    while (!uncheckedActions.isEmpty()) {
      ActionAndLookupData actionAndLookupData = uncheckedActions.removeFirst();
      Action action = actionAndLookupData.actionAnalysisMetadata();
      ArrayList<DerivedArtifact> artifactsToCheck = new ArrayList<>();
      ArrayList<ActionLookupData> newlyDiscoveredActions = new ArrayList<>();
      ArrayList<SourceArtifact> sourceTargetsToCheck = new ArrayList<>();

      if (action.mayInsensitivelyPropagateInputs()) {
        // Rewinding this action won't recreate the missing input. We need to also rewind this
        // action's non-source inputs and the actions which created those inputs, as well as the
        // source inputs that a lost output of this action resolves to.
        addPropagatingActionDepsAndGetNewlyVisitedArtifactsAndActions(
            rewindGraph,
            actionAndLookupData,
            artifactsToCheck,
            newlyDiscoveredActions,
            sourceTargetsToCheck,
            nestedSetDeps,
            lostInputsAndTransitiveOwners,
            lostResolvedPaths);
      }

      for (SourceArtifact sourceTarget : sourceTargetsToCheck) {
        FileValue file = fileValueOf(sourceTarget, env);
        if (file == null) {
          missingDependencies = true;
          continue;
        }
        // A symlink action records the source's declared path in its output's metadata, while an
        // action file system records the fully resolved one, which differs below a symlinked
        // directory.
        boolean lost =
            lostResolvedPaths.contains(sourceTarget.getPath().asFragment())
                || lostResolvedPaths.contains(
                    file.realRootedPath(sourceTarget.getRootedPath()).asPath().asFragment());
        if (lost && rewindLostSourceFile(rewindGraph, sourceTarget, file)) {
          rewindGraph.putEdge(actionAndLookupData.lookupData(), sourceTarget);
        }
      }

      for (ActionLookupData actionLookupData : newlyDiscoveredActions) {
        Action additionalAction =
            ActionUtils.getActionForLookupData(
                env, actionLookupData, /* crashIfActionOwnerMissing= */ !allowSkyframeRestarts());
        if (additionalAction == null) {
          missingDependencies = true;
          continue;
        }
        depsToRewind.add(additionalAction);
        uncheckedActions.add(new ActionAndLookupData(actionLookupData, additionalAction));

        // We need to consider all aggregator inputs to a symlink action as lost. Otherwise we'd
        // need to have a 1:1 mapping of lost artifacts to aggregator inputs, since the symlink
        // action changes their paths.
        if (additionalAction.isAggregator() && !action.isAggregator()) {
          lostInputsAndTransitiveOwners.addAll(additionalAction.getInputs().toList());
        }
      }
      for (DerivedArtifact artifact : artifactsToCheck) {
        Map<ActionLookupData, ActionAnalysisMetadata> actionMap =
            getActionsForLostArtifact(artifact, env, lostInputsAndTransitiveOwners);
        if (actionMap == null) {
          missingDependencies = true;
          continue;
        }
        ImmutableList<ActionAndLookupDataOrTemplate> newlyVisitedActions =
            addArtifactDepsAndGetNewlyVisitedActions(rewindGraph, artifact, actionMap);
        depsToRewind.addAll(actionAnalysisMetadatas(newlyVisitedActions));
        filterActionAndLookupDataTo(newlyVisitedActions, uncheckedActions);
      }
    }
    return missingDependencies
        ? CheckActionsStatus.MISSING_DEPENDENCIES
        : CheckActionsStatus.SUCCESS;
  }

  private static void filterActionAndLookupDataTo(
      ImmutableList<ActionAndLookupDataOrTemplate> actions, ArrayDeque<ActionAndLookupData> queue) {
    for (ActionAndLookupDataOrTemplate action : actions) {
      switch (action) {
        case ActionAndLookupData actionAndLookupData -> queue.add(actionAndLookupData);
        case TemplateWrapper ignored -> {}
      }
    }
  }

  /**
   * For a propagating {@code action} with key {@code actionKey}, add its generated inputs' keys to
   * {@code rewindGraph}, add edges from {@code actionKey} to those keys, add any {@link Artifact}s
   * to {@code newlyVisitedArtifacts}, and add any {@link ActionLookupData}s to {@code
   * newlyVisitedActions}. Source inputs that a lost input might resolve to are added to {@code
   * sourceTargetsToCheck} instead.
   */
  private void addPropagatingActionDepsAndGetNewlyVisitedArtifactsAndActions(
      MutableGraph<SkyKey> rewindGraph,
      ActionAndLookupData actionAndLookupData,
      ArrayList<DerivedArtifact> newlyVisitedArtifacts,
      ArrayList<ActionLookupData> newlyVisitedActions,
      ArrayList<SourceArtifact> sourceTargetsToCheck,
      SetMultimap<ActionAndLookupData, ArtifactNestedSetKey> nestedSetDeps,
      Set<ActionInput> lostInputsAndTransitiveOwners,
      ImmutableSet<PathFragment> lostResolvedPaths) {
    Action action = actionAndLookupData.actionAnalysisMetadata();
    ActionLookupData actionKey = actionAndLookupData.lookupData();

    for (Artifact input : action.getInputs().toList()) {
      if (input instanceof SourceArtifact sourceArtifact) {
        // A source input can't be recreated, but if a lost input is a symlink to it, e.g. the
        // output of a symlink action, it is the source file's contents that are gone. A source file
        // served from the remote repo contents cache is recovered by rewinding the fetch of its
        // repo, on which this action depends through the source artifact.
        if (!lostResolvedPaths.isEmpty()) {
          sourceTargetsToCheck.add(sourceArtifact);
        }
        continue;
      }

      if (action.isAggregator()
          // Filesets may be nested/composed. Only the outermost Fileset will be in the owners map,
          // but we need to rewind the whole chain to get to the lost input's generating action.
          && !input.isFileset()
          && !lostInputsAndTransitiveOwners.contains(input)) {
        continue;
      }

      SkyKey artifactKey = Artifact.key(input);
      boolean newlyVisited = rewindGraph.addNode(artifactKey);
      if (newlyVisited) {
        if (artifactKey instanceof Artifact) {
          newlyVisitedArtifacts.add((DerivedArtifact) artifactKey);
        } else if (artifactKey instanceof ActionLookupData actionLookupData) {
          newlyVisitedActions.add(actionLookupData);
        }
      }
      rewindGraph.putEdge(actionKey, artifactKey);
    }

    // Record the action's NestedSet inputs as dependencies to be rewound.
    action
        .getInputs()
        .getNonLeaves()
        .forEach(
            nestedSet ->
                nestedSetDeps.put(actionAndLookupData, ArtifactNestedSetKey.create(nestedSet)));

    // Rewinding ignores artifacts returned by Action#getAllowedDerivedInputs because:
    // 1) the set of actions with non-throwing implementations of getAllowedDerivedInputs,
    // 2) the set of actions that "mayInsensitivelyPropagateInputs",
    // should have no overlap. Log a bug report if we see such an action:
    if (action.discoversInputs()) {
      bugReporter.sendBugReport(
          new IllegalStateException(
              String.format(
                  "Action insensitively propagates and discovers inputs. actionKey: %s, action: "
                      + "%.10000s",
                  actionKey, action)));
    }
  }

  /**
   * For an artifact {@code artifact} with generating actions (and their associated {@link
   * ActionLookupData}) {@code actionMap}, add those actions' keys to {@code rewindGraph} and add
   * edges from {@code artifact} to those keys.
   *
   * <p>Returns a list of key+action pairs for each action whose key was newly added to the graph.
   */
  private static ImmutableList<ActionAndLookupDataOrTemplate>
      addArtifactDepsAndGetNewlyVisitedActions(
          MutableGraph<SkyKey> rewindGraph,
          Artifact artifact,
          Map<ActionLookupData, ActionAnalysisMetadata> actionMap) {

    ImmutableList.Builder<ActionAndLookupDataOrTemplate> newlyVisitedActions =
        ImmutableList.builderWithExpectedSize(actionMap.size());
    SkyKey artifactKey = Artifact.key(artifact);
    for (Map.Entry<ActionLookupData, ActionAnalysisMetadata> actionEntry : actionMap.entrySet()) {
      ActionLookupData actionKey = actionEntry.getKey();
      if (rewindGraph.addNode(actionKey)) {
        newlyVisitedActions.add(
            switch (actionEntry.getValue()) {
              case Action action -> new ActionAndLookupData(actionKey, action);
              case ActionTemplate<?> template -> new TemplateWrapper(template);
              default ->
                  throw new IllegalStateException(
                      "ActionAnalysisMetadata " + actionEntry.getValue() + " of unexpected type");
            });
      }
      if (!artifactKey.equals(actionKey)) {
        rewindGraph.putEdge(artifactKey, actionKey);
      }
    }
    return newlyVisitedActions.build();
  }

  /**
   * Returns the map of {@code lostInput}'s execution-phase dependencies (i.e. generating actions),
   * keyed by their {@link ActionLookupData} keys, or {@code null} if any of those dependencies are
   * not done.
   */
  @Nullable
  private Map<ActionLookupData, ActionAnalysisMetadata> getActionsForLostArtifact(
      DerivedArtifact lostInput, Environment env, Set<ActionInput> lostInputsAndTransitiveOwners)
      throws InterruptedException {
    ImmutableSet<ActionLookupData> actionExecutionDeps = getActionExecutionDeps(lostInput, env);
    if (actionExecutionDeps == null) {
      return null;
    }

    Map<ActionLookupData, ActionAnalysisMetadata> actions =
        Maps.newHashMapWithExpectedSize(actionExecutionDeps.size());
    Map<ActionLookupData, ActionAnalysisMetadata> skippedActions = new HashMap<>();
    boolean missingAction = false;
    for (ActionLookupData dep : actionExecutionDeps) {
      ActionAnalysisMetadata actionAnalysisMetadata = getActionAnalysisMetadata(env, dep);
      if (actionAnalysisMetadata == null) {
        missingAction = true;
        continue;
      }
      // Keep all actions unless we're working with an action template expansion. In that case, only
      // keep actions that output at least one lost input.
      if (!lostInput.isTreeArtifact()
          || dep.equals(lostInput.getGeneratingActionKey())
          || actionAnalysisMetadata.getOutputs().stream()
              .anyMatch(lostInputsAndTransitiveOwners::contains)) {
        actions.put(dep, actionAnalysisMetadata);
      } else {
        skippedActions.put(dep, actionAnalysisMetadata);
      }
    }
    if (missingAction) {
      return null;
    }
    if (actions.size() == 1 && !skippedActions.isEmpty()) {
      // No action of the expansion outputs a lost input, so the lost inputs don't identify the
      // files of the tree artifact, e.g. because they are files of a symlink to it. Rewinding only
      // the template wouldn't recreate any of them, so keep all actions.
      actions.putAll(skippedActions);
    }
    return actions;
  }

  @Nullable
  private ActionAnalysisMetadata getActionAnalysisMetadata(
      Environment env, ActionLookupData actionLookupData) throws InterruptedException {
    ActionLookupValue actionLookupValue =
        ArtifactFunction.getActionLookupValue(
            actionLookupData.getActionLookupKey(),
            env,
            /* crashIfActionOwnerMissing= */ !allowSkyframeRestarts());
    if (actionLookupValue == null) {
      return null;
    }
    return actionLookupValue.getActions().get(actionLookupData.getActionIndex());
  }

  /**
   * Returns the set of {@code lostInput}'s execution-phase dependencies (i.e. generating actions),
   * or {@code null} if any of those dependencies are not done.
   */
  @Nullable
  private ImmutableSet<ActionLookupData> getActionExecutionDeps(
      DerivedArtifact lostInput, Environment env) throws InterruptedException {
    if (!lostInput.isTreeArtifact()) {
      return ImmutableSet.of(lostInput.getGeneratingActionKey());
    }
    ArtifactDependencies artifactDependencies =
        ArtifactDependencies.discoverDependencies(
            lostInput, env, /* crashIfActionOwnerMissing= */ !allowSkyframeRestarts());
    if (artifactDependencies == null) {
      return null;
    }

    if (!artifactDependencies.isTemplateActionForTreeArtifact()) {
      return ImmutableSet.of(lostInput.getGeneratingActionKey());
    }

    // This ignores the ActionTemplateExpansionKey dependency of the template artifact because we
    // expect to never need to rewind that.
    ImmutableList<ActionLookupData> actionTemplateExpansionKeys =
        artifactDependencies.getActionTemplateExpansionKeys(env);
    if (actionTemplateExpansionKeys == null) {
      return null;
    }
    return ImmutableSet.<ActionLookupData>builder()
        .add(lostInput.getGeneratingActionKey())
        .addAll(actionTemplateExpansionKeys)
        .build();
  }

  private boolean shouldRecordRewindEventSample() {
    return rewindEventSampleCounter.getAndIncrement() < MAX_ACTION_REWIND_EVENTS;
  }

  private boolean allowSkyframeRestarts() {
    return cachingDependenciesSupplier.get().mode().isRetrievalEnabled();
  }

  private static ActionRewindEvent createLostOutputRewindEvent(
      TopLevelActionLookupKeyWrapper failedKey,
      Reset rewindPlan,
      ImmutableList<LostInputRecord> lostOutputRecords) {
    return createRewindEventBuilder(rewindPlan, lostOutputRecords)
        .setTopLevelActionLookupKeyDescription(failedKey.actionLookupKey().toString())
        .build();
  }

  private static ActionRewindEvent createLostInputRewindEvent(
      Action failedAction, Reset rewindPlan, ImmutableList<LostInputRecord> lostInputRecords) {
    return createRewindEventBuilder(rewindPlan, lostInputRecords)
        .setActionDescription(
            ActionDescription.newBuilder()
                .setType(failedAction.getMnemonic())
                .setRuleLabel(failedAction.getOwner().getLabel().toString()))
        .build();
  }

  private static ActionRewindEvent.Builder createRewindEventBuilder(
      Reset rewindPlan, ImmutableList<LostInputRecord> lostInputRecords) {
    return ActionRewindEvent.newBuilder()
        .addAllLostInputs(
            lostInputRecords.stream()
                .limit(MAX_LOST_INPUTS_RECORDED)
                .map(
                    lostInputRecord ->
                        LostInput.newBuilder()
                            .setPath(lostInputRecord.lostInputPath())
                            .setDigest(lostInputRecord.lostInputDigest())
                            .build())
                .collect(toImmutableList()))
        .setTotalLostInputsCount(lostInputRecords.size())
        .setInvalidatedNodesCount(rewindPlan.rewindGraph().nodes().size());
  }

  private record LostInputRecord(String lostInputDigest, String lostInputPath) {
    LostInputRecord {
      requireNonNull(lostInputDigest, "lostInputDigest");
      requireNonNull(lostInputPath, "lostInputPath");
    }
  }

  private sealed interface ActionAndLookupDataOrTemplate
      permits TemplateWrapper, ActionAndLookupData {
    ActionAnalysisMetadata actionAnalysisMetadata();
  }

  private record TemplateWrapper(ActionTemplate<?> actionAnalysisMetadata)
      implements ActionAndLookupDataOrTemplate {
    private TemplateWrapper {
      requireNonNull(actionAnalysisMetadata, "actionAnalysisMetadata");
    }
  }

  private record ActionAndLookupData(ActionLookupData lookupData, Action actionAnalysisMetadata)
      implements ActionAndLookupDataOrTemplate {
    private ActionAndLookupData {
      requireNonNull(lookupData, "lookupData");
      requireNonNull(actionAnalysisMetadata, "actionAnalysisMetadata");
    }
  }

  private static List<ActionAnalysisMetadata> actionAnalysisMetadatas(
      List<ActionAndLookupDataOrTemplate> newlyVisitedActions) {
    return Lists.transform(
        newlyVisitedActions, ActionAndLookupDataOrTemplate::actionAnalysisMetadata);
  }
}
