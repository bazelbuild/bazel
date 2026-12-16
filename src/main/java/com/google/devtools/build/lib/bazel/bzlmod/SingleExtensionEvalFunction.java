// Copyright 2021 The Bazel Authors. All rights reserved.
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
//

package com.google.devtools.build.lib.bazel.bzlmod;

import static com.google.common.collect.ImmutableBiMap.toImmutableBiMap;
import static com.google.common.collect.ImmutableSet.toImmutableSet;
import static java.util.Objects.requireNonNull;
import static java.util.stream.Collectors.joining;

import com.google.common.base.Throwables;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.devtools.build.lib.analysis.BlazeDirectories;
import com.google.devtools.build.lib.bazel.bzlmod.RunnableExtension.RunModuleExtensionResult;
import com.google.devtools.build.lib.bazel.repository.RepoMetadataRequirements;
import com.google.devtools.build.lib.bazel.repository.RepositoryOptions.LockfileMode;
import com.google.devtools.build.lib.bazel.repository.RepositoryOptions.RequireRepoExtensionMetadataMode;
import com.google.devtools.build.lib.bazel.repository.downloader.DownloadManager;
import com.google.devtools.build.lib.bazel.repository.starlark.NeedsSkyframeRestartException;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.profiler.Profiler;
import com.google.devtools.build.lib.profiler.ProfilerTask;
import com.google.devtools.build.lib.profiler.SilentCloseable;
import com.google.devtools.build.lib.rules.repository.RepoRecordedInput;
import com.google.devtools.build.lib.runtime.ProcessWrapper;
import com.google.devtools.build.lib.runtime.RepositoryRemoteExecutor;
import com.google.devtools.build.lib.server.FailureDetails.ExternalDeps.Code;
import com.google.devtools.build.lib.skyframe.PrecomputedValue;
import com.google.devtools.build.lib.skyframe.rewinding.RepoRewinding;
import com.google.devtools.build.skyframe.SkyFunction;
import com.google.devtools.build.skyframe.SkyFunction.Reset;
import com.google.devtools.build.skyframe.SkyFunctionException;
import com.google.devtools.build.skyframe.SkyFunctionException.Transience;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;
import com.google.devtools.build.skyframe.WorkerSkyKeyComputeState;
import java.util.Arrays;
import java.util.List;
import java.util.Optional;
import java.util.concurrent.CancellationException;
import java.util.concurrent.ExecutionException;
import java.util.function.Function;
import java.util.function.Supplier;
import javax.annotation.Nullable;
import net.starlark.java.eval.EvalException;
import net.starlark.java.eval.Starlark;
import net.starlark.java.eval.StarlarkSemantics;

/**
 * Evaluates a single module extension. This function loads the .bzl file containing the extension,
 * runs its implementation function with a module_ctx object containing all relevant information,
 * and returns the generated repos.
 */
public class SingleExtensionEvalFunction implements SkyFunction {
  private final BlazeDirectories directories;
  private final HiddenLockfileCache hiddenLockfileCache;
  private final Supplier<ImmutableMap<String, String>> repoEnvSupplier;
  private final Supplier<ImmutableMap<String, String>> nonstrictRepoEnvSupplier;

  private double timeoutScaling = 1.0;
  @Nullable private ProcessWrapper processWrapper = null;
  @Nullable private RepositoryRemoteExecutor repositoryRemoteExecutor = null;
  @Nullable private DownloadManager downloadManager = null;

  public SingleExtensionEvalFunction(
      BlazeDirectories directories,
      HiddenLockfileCache hiddenLockfileCache,
      Supplier<ImmutableMap<String, String>> repoEnvSupplier,
      Supplier<ImmutableMap<String, String>> nonstrictRepoEnvSupplier) {
    this.directories = directories;
    this.hiddenLockfileCache = hiddenLockfileCache;
    this.repoEnvSupplier = repoEnvSupplier;
    this.nonstrictRepoEnvSupplier = nonstrictRepoEnvSupplier;
  }

  public void setDownloadManager(DownloadManager downloadManager) {
    this.downloadManager = downloadManager;
  }

  public void setTimeoutScaling(double timeoutScaling) {
    this.timeoutScaling = timeoutScaling;
  }

  public void setProcessWrapper(ProcessWrapper processWrapper) {
    this.processWrapper = processWrapper;
  }

  public void setRepositoryRemoteExecutor(RepositoryRemoteExecutor repositoryRemoteExecutor) {
    this.repositoryRemoteExecutor = repositoryRemoteExecutor;
  }

  @Nullable
  @Override
  public SkyValue compute(SkyKey skyKey, Environment env)
      throws SingleExtensionEvalFunctionException, InterruptedException {
    ModuleExtensionId extensionId = (ModuleExtensionId) skyKey.argument();
    // Both checking the lockfile entry and running the extension happen in a worker thread so that
    // neither has to start over after a Skyframe restart.
    // See below (the `catch CancellationException` clause) for why there's a `while` loop here.
    while (true) {
      var state = env.getState(WorkerSkyKeyComputeState<SingleExtensionValue>::new);
      try {
        return state.startOrContinueWork(
            env,
            "module-extension-" + extensionId,
            (workerEnv) -> computeInternal(workerEnv, extensionId));
      } catch (ExecutionException e) {
        // The extension may have read a file of a cached repo that the remote cache has lost.
        // Rather than failing the build, refetch that repo and run the extension again. It aborts
        // at the first lost file, so this repeats once per affected repo.
        Reset reset = RepoRewinding.resetForLostRepoFile(skyKey, e);
        if (reset != null) {
          return reset;
        }
        Throwables.throwIfInstanceOf(e.getCause(), SingleExtensionEvalFunctionException.class);
        Throwables.throwIfInstanceOf(e.getCause(), InterruptedException.class);
        Throwables.throwIfUnchecked(e.getCause());
        throw new IllegalStateException(
            "unexpected exception type: " + e.getCause().getClass(), e.getCause());
      } catch (CancellationException e) {
        // This can only happen if the state object was invalidated due to memory pressure, in
        // which case we can simply reattempt eval.
      }
    }
  }

  /**
   * The actual SkyFunction logic, run in a worker thread. Note that, although the worker thread
   * never sees Skyframe restarts, {@code env.valuesMissing()} can still be true due to deps in
   * error. So this function still needs to return {@code null} when appropriate. See Javadoc of
   * {@link com.google.devtools.build.skyframe.WorkerSkyFunctionEnvironment} for more information.
   */
  @Nullable
  private SingleExtensionValue computeInternal(Environment env, ModuleExtensionId extensionId)
      throws SingleExtensionEvalFunctionException, InterruptedException {
    StarlarkSemantics starlarkSemantics = PrecomputedValue.STARLARK_SEMANTICS.get(env);
    if (starlarkSemantics == null) {
      return null;
    }
    RequireRepoExtensionMetadataMode requireRepoExtensionMetadataMode =
        requireNonNull(RepoMetadataRequirements.REQUIRE_REPO_EXTENSION_METADATA.get(env));
    SingleExtensionUsagesValue usagesValue =
        (SingleExtensionUsagesValue) env.getValue(SingleExtensionUsagesValue.key(extensionId));
    if (usagesValue == null) {
      return null;
    }
    RunnableExtension extension;
    try {
      if (extensionId.isInnate()) {
        extension = InnateRunnableExtension.load(extensionId, usagesValue, starlarkSemantics, env);
      } else {
        extension =
            RegularRunnableExtension.load(
                extensionId,
                usagesValue,
                starlarkSemantics,
                env,
                directories,
                repoEnvSupplier.get(),
                nonstrictRepoEnvSupplier.get(),
                timeoutScaling,
                processWrapper,
                repositoryRemoteExecutor,
                downloadManager);
      }
    } catch (ExternalDepsException e) {
      throw new SingleExtensionEvalFunctionException(e);
    }
    if (extension == null) {
      return null;
    }

    // Check the lockfile first for that module extension
    LockfileMode lockfileMode = BazelLockFileFunction.LOCKFILE_MODE.get(env);
    int currentFactsVersion = extension.getFactsVersion();
    Facts lockfileFacts = Facts.EMPTY;
    // Store workspace lockfile facts separately for validation in ERROR mode
    Facts workspaceLockfileFacts = Facts.EMPTY;
    if (!lockfileMode.equals(LockfileMode.OFF)) {
      BazelLockFileValue workspaceLockfile =
          (BazelLockFileValue) env.getValue(BazelLockFileValue.KEY);
      if (workspaceLockfile == null) {
        return null;
      }
      BazelLockFileValue hiddenLockfile = hiddenLockfileCache.get();
      // The facts recorded by the most recent actual evaluation of the extension, if there is
      // such a record at the current facts_version. Unlike the workspace lockfile, the hidden
      // lockfile is not subject to manual edits or merges, so this can be compared against the
      // workspace lockfile's facts to detect that they have been modified.
      @Nullable Facts hiddenLockfileFacts = null;
      if (hiddenLockfile.getFacts().containsKey(extensionId)
          && hiddenLockfile.getFactsVersions().getOrDefault(extensionId, 0)
              == currentFactsVersion) {
        hiddenLockfileFacts = hiddenLockfile.getFacts().get(extensionId);
      }
      // Prefer the workspace lockfile facts when present, falling back to the hidden lockfile.
      // In both cases, facts whose stored factsVersion differs from the current extension's
      // facts_version are discarded: the extension's schema may have changed.
      if (workspaceLockfile.getFacts().containsKey(extensionId)) {
        int workspaceFactsVersion =
            workspaceLockfile.getFactsVersions().getOrDefault(extensionId, 0);
        if (workspaceFactsVersion == currentFactsVersion) {
          workspaceLockfileFacts = workspaceLockfile.getFacts().get(extensionId);
          lockfileFacts = workspaceLockfileFacts;
        }
      } else if (hiddenLockfileFacts != null) {
        lockfileFacts = hiddenLockfileFacts;
      }
      var lockedExtensionMap = workspaceLockfile.getModuleExtensions().get(extensionId);
      var lockedExtension =
          lockedExtensionMap == null ? null : lockedExtensionMap.get(extension.getEvalFactors());
      if (lockedExtension == null) {
        lockedExtensionMap = hiddenLockfile.getModuleExtensions().get(extensionId);
        lockedExtension =
            lockedExtensionMap == null ? null : lockedExtensionMap.get(extension.getEvalFactors());
      }
      if (lockedExtension != null) {
        try (SilentCloseable c =
            Profiler.instance()
                .profile(ProfilerTask.BZLMOD, () -> "check lockfile for " + extensionId)) {
          SingleExtensionValue singleExtensionValue =
              tryGettingValueFromLockFile(
                  env,
                  extensionId,
                  extension,
                  usagesValue,
                  extension.getEvalFactors(),
                  lockedExtension,
                  lockfileFacts,
                  hiddenLockfileFacts);
          if (singleExtensionValue != null) {
            return singleExtensionValue;
          }
        } catch (NeedsSkyframeRestartException e) {
          return null;
        }
      }
    }

    // Run that extension!
    RunModuleExtensionResult moduleExtensionResult;
    try {
      moduleExtensionResult =
          extension.run(
              env,
              usagesValue,
              starlarkSemantics,
              extensionId,
              lockfileFacts,
              requireRepoExtensionMetadataMode);
    } catch (EvalException e) {
      if (RepoRewinding.isRecoverableLostRepoFile(e)) {
        // Keep the lost file as the cause so that compute can recover it. Since the build recovers,
        // this is not a failure to report.
        throw new SingleExtensionEvalFunctionException(
            ExternalDepsException.withCauseAndMessage(
                Code.EXTENSION_EVAL_ERROR,
                RepoRewinding.findLostRepoFile(e),
                "error evaluating module extension %s",
                extensionId),
            Transience.TRANSIENT);
      }
      var error =
          ExternalDepsException.withMessage(
              Code.EXTENSION_EVAL_ERROR, "error evaluating module extension %s", extensionId);
      if (e.getCause() instanceof ExternalDepsException) {
        // The dependency error has already been reported.
        throw new SingleExtensionEvalFunctionException(error);
      }
      env.getListener().handle(Event.error(e.getInnermostLocation(), e.getMessageWithStack()));
      // The extension may have failed before it could record all its inputs.
      throw new SingleExtensionEvalFunctionException(error, Transience.TRANSIENT);
    } catch (ExternalDepsException e) {
      throw new SingleExtensionEvalFunctionException(e);
    }
    if (moduleExtensionResult == null) {
      return null;
    }
    ImmutableMap<String, RepoSpec> generatedRepoSpecs = moduleExtensionResult.generatedRepoSpecs();
    ModuleExtensionMetadata moduleExtensionMetadata =
        moduleExtensionResult.moduleExtensionMetadata();

    if (!lockfileMode.equals(LockfileMode.OFF)) {
      var nonVisibleRepoNames =
          moduleExtensionResult.recordedInputs().stream()
              .filter(
                  inputAndValue ->
                      inputAndValue.input() instanceof RepoRecordedInput.RecordedRepoMapping
                          && inputAndValue.value() == null)
              .map(entry -> (RepoRecordedInput.RecordedRepoMapping) entry.input())
              .map(RepoRecordedInput.RecordedRepoMapping::apparentName)
              .map(apparentName -> "@" + apparentName)
              .collect(joining(", "));
      if (!nonVisibleRepoNames.isEmpty()) {
        env.getListener()
            .handle(
                Event.warn(
                    String.format(
                        "The module extension %s produced an invalid lockfile entry because it"
                            + " referenced %s. Please report this issue to its maintainers.",
                        extensionId, nonVisibleRepoNames)));
      }
    }
    if (lockfileMode.equals(LockfileMode.ERROR) && !moduleExtensionMetadata.getReproducible()) {
      // The extension is not reproducible and can't be in the lockfile, since an existing (but
      // possibly out-of-date) entry would have been handled by tryGettingValueFromLockFile above.
      throw new SingleExtensionEvalFunctionException(
          ExternalDepsException.withMessage(
              Code.BAD_LOCKFILE,
              "The module extension '%s'%s does not exist in the lockfile",
              extensionId,
              extension.getEvalFactors().isEmpty()
                  ? ""
                  : " for platform " + extension.getEvalFactors()));
    }
    var newFacts = moduleExtensionMetadata.getFacts();
    // In ERROR mode, validate facts only against the workspace lockfile, not the hidden lockfile.
    // The hidden lockfile may contain stale facts from a different version (e.g., after a
    // rollback), which would cause false-positive validation errors.
    if (lockfileMode.equals(LockfileMode.ERROR) && !newFacts.equals(workspaceLockfileFacts)) {
      String reason =
          "the extension '%s' has changed its facts: %s != %s"
              .formatted(
                  extensionId,
                  Starlark.repr(newFacts.value(), starlarkSemantics),
                  Starlark.repr(workspaceLockfileFacts.value(), starlarkSemantics));
      throw createOutdatedLockfileException(reason);
    }

    Optional<LockfileModuleExtensionMetadata> lockfileModuleExtensionMetadata =
        LockfileModuleExtensionMetadata.of(moduleExtensionMetadata);
    Optional<LockFileModuleExtension.WithFactors> lockFileInfo;
    // At this point the extension has been evaluated successfully, but SingleExtensionEvalFunction
    // may still fail if imported repositories were not generated. However, since imports do not
    // influence the evaluation of the extension and the validation also runs when the extension
    // result is taken from the lockfile, we can already populate the lockfile info. This is
    // necessary to prevent the extension from rerunning when only the imports change.
    if (lockfileMode != LockfileMode.OFF) {
      lockFileInfo =
          Optional.of(
              new LockFileModuleExtension.WithFactors(
                  extension.getEvalFactors(),
                  LockFileModuleExtension.builder()
                      .setBzlTransitiveDigest(extension.getBzlTransitiveDigest())
                      .setUsagesDigest(
                          SingleExtensionUsagesValue.hashForEvaluation(
                              GsonTypeAdapterUtil.SINGLE_EXTENSION_USAGES_VALUE_GSON, usagesValue))
                      .setRecordedInputs(moduleExtensionResult.recordedInputs())
                      .setGeneratedRepoSpecs(generatedRepoSpecs)
                      .setModuleExtensionMetadata(lockfileModuleExtensionMetadata)
                      .build()));
    } else {
      lockFileInfo = Optional.empty();
    }
    return createSingleExtensionValue(
        generatedRepoSpecs,
        lockfileModuleExtensionMetadata,
        extensionId,
        usagesValue,
        lockFileInfo,
        newFacts,
        currentFactsVersion,
        env);
  }

  /**
   * Tries to get the evaluation result from the lockfile, if it's still up-to-date. Otherwise,
   * returns {@code null}.
   *
   * @param facts the facts to attach to the reused result (workspace lockfile facts if present,
   *     otherwise the hidden lockfile's)
   * @param hiddenLockfileFacts the facts recorded by the most recent actual evaluation of the
   *     extension (kept in the hidden lockfile), or {@code null} if there is no such record
   * @throws NeedsSkyframeRestartException in case we need a skyframe restart. Note that we
   *     <em>don't</em> return {@code null} in this case!
   */
  @Nullable
  private SingleExtensionValue tryGettingValueFromLockFile(
      Environment env,
      ModuleExtensionId extensionId,
      RunnableExtension extension,
      SingleExtensionUsagesValue usagesValue,
      ModuleExtensionEvalFactors evalFactors,
      LockFileModuleExtension lockedExtension,
      Facts facts,
      @Nullable Facts hiddenLockfileFacts)
      throws SingleExtensionEvalFunctionException,
          InterruptedException,
          NeedsSkyframeRestartException {
    LockfileMode lockfileMode = BazelLockFileFunction.LOCKFILE_MODE.get(env);
    DiffRecorder diffRecorder =
        new DiffRecorder(/* recordMessages= */ lockfileMode.equals(LockfileMode.ERROR));
    try {
      // Put faster diff detections earlier, so that we can short-circuit in UPDATE mode.
      if (!Arrays.equals(
          extension.getBzlTransitiveDigest(), lockedExtension.getBzlTransitiveDigest())) {
        diffRecorder.record(
            "the implementation of the extension '"
                + extensionId
                + "' or one of its transitive .bzl files has changed");
      }
      // Check extension data in lockfile is still valid, disregarding usage information that is not
      // relevant for the evaluation of the extension.
      if (!Arrays.equals(
          SingleExtensionUsagesValue.hashForEvaluation(
              GsonTypeAdapterUtil.SINGLE_EXTENSION_USAGES_VALUE_GSON, usagesValue),
          lockedExtension.getUsagesDigest())) {
        diffRecorder.record("the usages of the extension '" + extensionId + "' have changed");
      }
      Optional<String> reason =
          didRecordedInputsChange(env, directories, lockedExtension.getRecordedInputs());
      if (reason.isPresent()) {
        diffRecorder.record(
            "an input to the extension '" + extensionId + "' changed: " + reason.get());
      }
      // The results of a reproducible extension are persisted in the hidden lockfile, so whether
      // such an extension reruns is determined by output base state. This could result in stale
      // facts in the workspace lockfile (e.g., modified externally by an edit or VCS merge) not
      // being recognized (in ERROR mode) or repaired (in UPDATE mode) depending on this essentially
      // invisible state. Since the hidden lockfile is meant to be a fully transparent optimization,
      // we avoid this by comparing the facts to the ones persisted in it, which have been obtained
      // from a prior evaluation of the extension. Since it is reproducible and no other diffs have
      // been detected up to this point, the facts must be what the workspace lockfile should
      // contain.
      if (lockedExtension.isReproducible()
          && !facts.equals(Facts.EMPTY)
          && !facts.equals(hiddenLockfileFacts)) {
        diffRecorder.record(
            "the facts recorded in the lockfile for the extension '"
                + extensionId
                + "' do not match the result of its most recent evaluation");
      }
    } catch (DiffFoundEarlyExitException ignored) {
      // ignored
    }
    if (!diffRecorder.anyDiffsDetected()) {
      return createSingleExtensionValue(
          lockedExtension.getGeneratedRepoSpecs(),
          lockedExtension.getModuleExtensionMetadata(),
          extensionId,
          usagesValue,
          Optional.of(new LockFileModuleExtension.WithFactors(evalFactors, lockedExtension)),
          facts,
          extension.getFactsVersion(),
          env);
    }
    // Reproducible extensions are always locked in the hidden lockfile to provide best-effort
    // speedups, but should never result in an error if out-of-date.
    if (lockfileMode.equals(LockfileMode.ERROR) && !lockedExtension.isReproducible()) {
      throw createOutdatedLockfileException(diffRecorder.getRecordedDiffMessages());
    }
    return null;
  }

  private static final class DiffFoundEarlyExitException extends Exception {}

  private static final class DiffRecorder {
    private boolean diffDetected = false;
    private final ImmutableList.Builder<String> diffMessages;

    DiffRecorder(boolean recordMessages) {
      diffMessages = recordMessages ? ImmutableList.builder() : null;
    }

    private void record(String message) throws DiffFoundEarlyExitException {
      diffDetected = true;
      if (diffMessages != null) {
        diffMessages.add(message);
      } else {
        throw new DiffFoundEarlyExitException();
      }
    }

    public boolean anyDiffsDetected() {
      return diffDetected;
    }

    public String getRecordedDiffMessages() {
      return String.join(",", diffMessages.build());
    }
  }

  private static Optional<String> didRecordedInputsChange(
      Environment env,
      BlazeDirectories directories,
      List<RepoRecordedInput.WithValue> recordedInputs)
      throws InterruptedException, NeedsSkyframeRestartException {
    // Check inputs in batches to prevent Skyframe cycles caused by outdated dependencies.
    for (ImmutableList<RepoRecordedInput.WithValue> batch :
        RepoRecordedInput.WithValue.splitIntoBatches(recordedInputs)) {
      Optional<String> outdated = RepoRecordedInput.isAnyValueOutdated(env, directories, batch);
      if (env.valuesMissing()) {
        throw new NeedsSkyframeRestartException();
      }
      if (outdated.isPresent()) {
        return outdated;
      }
    }
    return Optional.empty();
  }

  private SingleExtensionValue createSingleExtensionValue(
      ImmutableMap<String, RepoSpec> generatedRepoSpecs,
      Optional<LockfileModuleExtensionMetadata> moduleExtensionMetadata,
      ModuleExtensionId extensionId,
      SingleExtensionUsagesValue usagesValue,
      Optional<LockFileModuleExtension.WithFactors> lockFileInfo,
      Facts facts,
      int factsVersion,
      Environment env)
      throws SingleExtensionEvalFunctionException {
    Optional<RootModuleFileFixup> fixup = Optional.empty();
    if (moduleExtensionMetadata.isPresent()
        && usagesValue.getExtensionUsages().containsKey(ModuleKey.ROOT)) {
      try {
        // TODO: ModuleExtensionMetadata#generateFixup should throw ExternalDepsException instead of
        // EvalException.
        fixup =
            moduleExtensionMetadata
                .get()
                .generateFixup(
                    usagesValue.getExtensionUsages().get(ModuleKey.ROOT),
                    generatedRepoSpecs.keySet(),
                    usagesValue.getRepoOverrides().entrySet().stream()
                        .filter(e -> e.getValue().isMain())
                        .map(e -> e.getKey())
                        .collect(toImmutableSet()));
      } catch (EvalException e) {
        env.getListener().handle(Event.error(e.getInnermostLocation(), e.getMessageWithStack()));
        throw new SingleExtensionEvalFunctionException(
            ExternalDepsException.withMessage(
                Code.BAD_MODULE,
                "error evaluating module extension %s in %s",
                extensionId.extensionName(),
                extensionId.bzlFileLabel()));
      }
    }

    return new SingleExtensionValue(
        generatedRepoSpecs,
        generatedRepoSpecs.keySet().stream()
            .collect(
                toImmutableBiMap(
                    e ->
                        SingleExtensionValue.repositoryName(
                            usagesValue.getExtensionUniqueName(), e),
                    Function.identity())),
        lockFileInfo,
        fixup,
        facts,
        factsVersion);
  }

  private static SingleExtensionEvalFunctionException createOutdatedLockfileException(
      String reason) {
    return new SingleExtensionEvalFunctionException(
        ExternalDepsException.withMessage(
            Code.BAD_LOCKFILE,
            "MODULE.bazel.lock is no longer up-to-date because %s. Please run `bazel mod deps"
                + " --lockfile_mode=update` to update your lockfile.",
            reason));
  }

  private static final class SingleExtensionEvalFunctionException extends SkyFunctionException {
    SingleExtensionEvalFunctionException(ExternalDepsException cause) {
      this(cause, Transience.PERSISTENT);
    }

    SingleExtensionEvalFunctionException(ExternalDepsException cause, Transience transience) {
      super(cause, transience);
    }
  }
}
