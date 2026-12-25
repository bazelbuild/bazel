// Copyright 2014 The Bazel Authors. All rights reserved.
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
package com.google.devtools.build.lib.actions;

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.base.Preconditions.checkState;

import com.google.auto.value.AutoValue;
import com.google.common.base.Preconditions;
import com.google.common.base.Predicate;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.common.collect.Iterables;
import com.google.common.flogger.GoogleLogger;
import com.google.devtools.build.lib.actions.Artifact.ArchivedTreeArtifact;
import com.google.devtools.build.lib.actions.Artifact.SourceArtifact;
import com.google.devtools.build.lib.actions.Artifact.TreeArtifact;
import com.google.devtools.build.lib.actions.Artifact.TreeFileArtifact;
import com.google.devtools.build.lib.actions.cache.ActionCache;
import com.google.devtools.build.lib.actions.cache.ActionCache.Entry.SerializableTreeArtifactValue;
import com.google.devtools.build.lib.actions.cache.Protos.ActionCacheStatistics.MissReason;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.events.EventHandler;
import com.google.devtools.build.lib.events.EventKind;
import com.google.devtools.build.lib.skyframe.TreeArtifactValue;
import com.google.devtools.build.lib.skyframe.TreeArtifactValue.ArchivedRepresentation;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.OutputPermissions;
import com.google.devtools.build.lib.vfs.PathFragment;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicLong;
import javax.annotation.Nullable;

/**
 * Checks whether an {@link Action} needs to be executed, or whether it has not changed since it was
 * last stored in the action cache. Must be informed of the new Action data after execution as well.
 *
 * <p>The fingerprint, input files names, and metadata (either mtimes or MD5sums) of each action are
 * cached in the action cache to avoid unnecessary rebuilds.
 *
 * <p>While instances of this class hold references to action and metadata cache instances, they are
 * otherwise lightweight, and should be constructed anew and discarded for each build request.
 */
public class ActionCacheChecker {
  private static final GoogleLogger logger = GoogleLogger.forEnclosingClass();

  private final ActionKeyContext actionKeyContext;
  private final Predicate<? super Action> executionFilter;
  private final ArtifactResolver artifactResolver;
  private final ProxyMetadataFactory proxyMetadataFactory;
  private final CacheConfig cacheConfig;
  private final AtomicLong totalCacheCheckSemaphoreWaitMillis = new AtomicLong(0);

  @Nullable private final ActionCache actionCache; // Null when not enabled.

  /** Cache config parameters for ActionCacheChecker. */
  @AutoValue
  public abstract static class CacheConfig {
    abstract boolean enabled();

    /**
     * Whether to store remote and proxy output metadata in the action cache and load it back during
     * cache checks.
     */
    abstract boolean storeOutputMetadata();

    /**
     * Whether to reconstruct missing cached file metadata for {@link SymlinkOutputAction} instances
     * from their primary input during cache checks. Only takes effect when {@link
     * #storeOutputMetadata()} is enabled.
     *
     * <p>Separate from {@link #storeOutputMetadata()} because output services that still write
     * symlinks to local disk must not synthesize a cache hit when a local symlink is missing.
     */
    abstract boolean reconstructOutputMetadata();

    /**
     * Targets for which all actions are unconditionally executed, as requested by {@code
     * --bust_action_caches}.
     */
    abstract ImmutableSet<Label> bustActionCachesTargets();

    public static Builder builder() {
      return new AutoValue_ActionCacheChecker_CacheConfig.Builder()
          .setReconstructOutputMetadata(false)
          .setBustActionCachesTargets(ImmutableSet.of());
    }

    /** Builder for ActionCacheChecker.CacheConfig. */
    @AutoValue.Builder
    public abstract static class Builder {
      public abstract Builder setEnabled(boolean value);

      public abstract Builder setStoreOutputMetadata(boolean value);

      public abstract Builder setReconstructOutputMetadata(boolean value);

      public abstract Builder setBustActionCachesTargets(ImmutableSet<Label> value);

      public abstract CacheConfig build();
    }
  }

  public ActionCacheChecker(
      @Nullable ActionCache actionCache,
      ArtifactResolver artifactResolver,
      ActionKeyContext actionKeyContext,
      Predicate<? super Action> executionFilter,
      ProxyMetadataFactory proxyMetadataFactory,
      @Nullable CacheConfig cacheConfig) {
    this.executionFilter = executionFilter;
    this.actionKeyContext = actionKeyContext;
    this.artifactResolver = artifactResolver;
    this.proxyMetadataFactory = proxyMetadataFactory;
    this.cacheConfig =
        cacheConfig != null
            ? cacheConfig
            : CacheConfig.builder().setEnabled(true).setStoreOutputMetadata(false).build();
    if (this.cacheConfig.enabled()) {
      this.actionCache = Preconditions.checkNotNull(actionCache);
    } else {
      this.actionCache = null;
    }
  }

  public boolean isActionExecutionProhibited(Action action) {
    return !executionFilter.apply(action);
  }

  /** Whether the action cache is enabled. */
  public boolean enabled() {
    return cacheConfig.enabled();
  }

  /**
   * Checks whether one of existing output paths is already used as a key. If yes, returns it -
   * otherwise uses first output file as a key
   */
  @Nullable
  private ActionCache.Entry getCacheEntry(Action action) {
    if (!cacheConfig.enabled()) {
      return null; // ignore existing cache when disabled.
    }
    return ActionCacheUtils.getCacheEntry(actionCache, action);
  }

  public void removeCacheEntry(Action action) {
    checkState(enabled(), "Action cache disabled");
    ActionCacheUtils.removeCacheEntry(actionCache, action);
  }

  @Nullable
  private static FileArtifactValue getCachedMetadata(
      @Nullable CachedOutputMetadata cachedOutputMetadata, Artifact artifact) {
    checkArgument(!artifact.isTreeArtifact());

    if (cachedOutputMetadata == null) {
      return null;
    }

    return cachedOutputMetadata.fileMetadata.get(artifact);
  }

  @Nullable
  private static TreeArtifactValue getCachedTreeMetadata(
      @Nullable CachedOutputMetadata cachedOutputMetadata, TreeArtifact artifact) {
    if (cachedOutputMetadata == null) {
      return null;
    }

    return cachedOutputMetadata.treeMetadata.get(artifact);
  }

  /**
   * Returns whether an action cache entry is up to date.
   *
   * @param entry action cache entry
   * @param action action to be validated.
   * @param actionKey the action key previously obtained from action.getKey()
   * @param actionInputs the action inputs; usually action.getInputs(), but might be a previously
   *     cached set of discovered inputs for actions that discover them.
   * @param outputMetadataStore metadata provider for action outputs.
   * @param cachedOutputMetadata cached metadata that should be used instead of {@code
   *     outputMetadataStore}.
   * @param outputChecker used to check whether remote metadata should be trusted.
   * @param effectiveEnvironment the effective client environment for the action.
   * @param actionExecutionSalt the action execution salt
   * @param outputPermissions the requested output permissions
   * @param useArchivedTreeArtifacts whether archived tree artifacts are enabled.
   * @return whether the action cache entry is valid.
   */
  private static boolean isUpToDate(
      ActionCache.Entry entry,
      Action action,
      Token token,
      String actionKey,
      NestedSet<Artifact> actionInputs,
      InputMetadataProvider inputMetadataProvider,
      OutputMetadataStore outputMetadataStore,
      @Nullable CachedOutputMetadata cachedOutputMetadata,
      @Nullable OutputChecker outputChecker,
      ImmutableMap<String, String> effectiveEnvironment,
      String actionExecutionSalt,
      OutputPermissions outputPermissions,
      boolean useArchivedTreeArtifacts)
      throws InterruptedException {
    var builder =
        new ActionCache.Entry.Builder(
            actionKey,
            action.discoversInputs(),
            effectiveEnvironment,
            actionExecutionSalt,
            outputPermissions,
            useArchivedTreeArtifacts);

    for (Artifact artifact : action.getOutputs()) {
      if (artifact instanceof TreeArtifact treeArtifact) {
        TreeArtifactValue treeMetadata = getCachedTreeMetadata(cachedOutputMetadata, treeArtifact);
        if (treeMetadata == null) {
          treeMetadata = getOutputTreeMetadataMaybe(outputMetadataStore, treeArtifact);
        }
        if (treeMetadata != null
            && shouldTrustTreeMetadata(treeArtifact, treeMetadata, outputChecker)) {
          builder.addOutputTree(treeArtifact, treeMetadata);
        } else {
          return false;
        }

      } else {
        FileArtifactValue metadata = getCachedMetadata(cachedOutputMetadata, artifact);
        if (metadata == null) {
          metadata = getOutputMetadataMaybe(outputMetadataStore, artifact);
        }
        if (metadata != null && shouldTrustMetadata(artifact, metadata, outputChecker)) {
          builder.addOutputFile(artifact, metadata);
        } else {
          return false;
        }
      }
    }
    addInputMetadata(action, actionInputs, inputMetadataProvider, builder);
    // Stash the input digest for reuse when the entry is written after execution. Actions that
    // discover inputs are excluded: their input set may still grow during execution, and their
    // discovered exec paths must be recorded individually.
    if (!action.discoversInputs()) {
      token.setInputDigest(builder.getInputDigest());
    }
    return Arrays.equals(entry.getDigest(), builder.build().getDigest());
  }

  private static void addInputMetadata(
      Action action,
      NestedSet<Artifact> actionInputs,
      InputMetadataProvider inputMetadataProvider,
      ActionCache.Entry.Builder builder) {
    var inputs = actionInputs.toList();
    if (!action.discoversInputs() && inputMetadataProvider.canProveUniqueExecPaths(inputs)) {
      builder.setInputDigest(
          MetadataDigestUtils.fromMetadata(
              inputs,
              Artifact::getExecPath,
              input -> getInputMetadataMaybe(inputMetadataProvider, input)));
    } else {
      for (Artifact input : inputs) {
        builder.addInputFile(input, getInputMetadataMaybe(inputMetadataProvider, input));
      }
    }
  }

  private static boolean shouldTrustMetadata(
      Artifact artifact, FileArtifactValue metadata, @Nullable OutputChecker outputChecker) {
    checkArgument(!artifact.isTreeArtifact());
    if (outputChecker == null) {
      return true;
    }
    return outputChecker.shouldTrustCachedMetadata(artifact, metadata);
  }

  private static boolean shouldTrustTreeMetadata(
      Artifact artifact, TreeArtifactValue treeMetadata, @Nullable OutputChecker outputChecker) {
    checkArgument(artifact.isTreeArtifact());
    if (outputChecker == null) {
      return true;
    }
    if (treeMetadata.getArchivedRepresentation().isPresent()) {
      ArchivedTreeArtifact archivedArtifact =
          treeMetadata
              .getArchivedRepresentation()
              .map(ArchivedRepresentation::archivedTreeFileArtifact)
              .orElseThrow();
      FileArtifactValue archivedMetadata =
          treeMetadata
              .getArchivedRepresentation()
              .map(ArchivedRepresentation::archivedFileValue)
              .orElseThrow();
      if (!outputChecker.shouldTrustCachedMetadata(archivedArtifact, archivedMetadata)) {
        return false;
      }
    }
    for (Map.Entry<TreeFileArtifact, FileArtifactValue> entry :
        treeMetadata.getChildValues().entrySet()) {
      TreeFileArtifact child = entry.getKey();
      FileArtifactValue childMetadata = entry.getValue();
      if (!outputChecker.shouldTrustCachedMetadata(child, childMetadata)) {
        return false;
      }
    }
    return true;
  }

  private boolean unconditionalExecution(Action action) {
    if (isActionExecutionProhibited(action)) {
      return false;
    }
    if (action.executeUnconditionally()) {
      checkState(action.isVolatile());
      return true;
    }
    return cacheConfig.bustActionCachesTargets().contains(action.getOwner().getLabel());
  }

  private static ImmutableMap<String, String> computeEffectiveEnvironment(
      Action action, Map<String, String> clientEnv) {
    ImmutableMap.Builder<String, String> builder = ImmutableMap.builder();
    for (String var : action.getClientEnvironmentVariables()) {
      String value = clientEnv.get(var);
      if (value != null) {
        builder.put(var, value);
      }
    }
    return builder.buildKeepingLast();
  }

  /**
   * The currently cached outputs when output metadata is stored (i.e., {@code
   * CacheConfig#shouldStoreOutputMetadata}).
   *
   * <p>Metadata retrieved from the filesystem overrides the cached metadata. This way, an action
   * will not be rerun if the cached metadata is still valid, unless the filesystem state needs to
   * be updated.
   */
  private record CachedOutputMetadata(
      ImmutableMap<Artifact, FileArtifactValue> fileMetadata,
      ImmutableMap<TreeArtifact, TreeArtifactValue> treeMetadata) {}

  private CachedOutputMetadata loadCachedOutputMetadata(
      Action action,
      ActionCache.Entry entry,
      InputMetadataProvider inputMetadataProvider,
      OutputMetadataStore outputMetadataStore)
      throws InterruptedException {
    ImmutableMap.Builder<Artifact, FileArtifactValue> mergedFileMetadata = ImmutableMap.builder();
    ImmutableMap.Builder<TreeArtifact, TreeArtifactValue> mergedTreeMetadata =
        ImmutableMap.builder();
    ImmutableSet<PathFragment> proxyOutputs = ImmutableSet.copyOf(entry.getProxyOutputs());

    for (Artifact artifact : action.getOutputs()) {
      if (artifact instanceof TreeArtifact parent) {

        if (proxyOutputs.contains(parent.getExecPath())) {
          try {
            TreeArtifactValue metadata = constructProxyTreeMetadata(parent);
            mergedTreeMetadata.put(parent, metadata);
          } catch (IOException e) {
            // Ignore - we'll get an action cache miss.
          }
          continue;
        }

        SerializableTreeArtifactValue cachedTreeMetadata = entry.getOutputTree(parent);
        if (cachedTreeMetadata == null) {
          continue;
        }

        Map<TreeFileArtifact, FileArtifactValue> childValues = new HashMap<>();
        // Load remote child file metadata from cache.
        cachedTreeMetadata
            .childValues()
            .forEach(
                (key, value) ->
                    childValues.put(TreeFileArtifact.createTreeOutput(parent, key), value));

        Optional<ArchivedRepresentation> archivedRepresentation =
            cachedTreeMetadata
                .archivedFileValue()
                .map(
                    fileArtifactValue ->
                        ArchivedRepresentation.create(
                            ArchivedTreeArtifact.createForTree(parent), fileArtifactValue));

        TreeArtifactValue filesystemTreeMetadata;
        try {
          filesystemTreeMetadata = outputMetadataStore.getTreeArtifactValue(parent);
        } catch (FileNotFoundException ignored) {
          filesystemTreeMetadata = null;
        } catch (IOException e) {
          // Ignore the cached metadata if we encountered an error when loading its counterpart from
          // the filesystem.
          logger.atWarning().withCause(e).log("Failed to load metadata for %s", parent);
          continue;
        }

        if (filesystemTreeMetadata != null) {
          // Filesystem metadata overrides the cached metadata.
          childValues.putAll(filesystemTreeMetadata.getChildValues());
          if (filesystemTreeMetadata.getArchivedRepresentation().isPresent()) {
            archivedRepresentation = filesystemTreeMetadata.getArchivedRepresentation();
          }
        }

        TreeArtifactValue.Builder merged = TreeArtifactValue.newBuilder(parent);
        childValues.forEach(merged::putChild);
        archivedRepresentation.ifPresent(merged::setArchivedRepresentation);

        mergedTreeMetadata.put(parent, merged.build());
      } else {
        FileArtifactValue cachedMetadata;
        if (proxyOutputs.contains(artifact.getExecPath())) {
          try {
            cachedMetadata = proxyMetadataFactory.createProxyMetadata(artifact);
          } catch (IOException e) {
            cachedMetadata = null;
          }
        } else {
          cachedMetadata = entry.getOutputFile(artifact);
        }

        if (cachedMetadata == null
            && cacheConfig.reconstructOutputMetadata()
            && action instanceof SymlinkOutputAction symlinkAction) {
          try {
            cachedMetadata =
                symlinkAction.reconstructOutputFileMetadata(artifact, inputMetadataProvider);
          } catch (IOException e) {
            logger.atWarning().withCause(e).log(
                "Failed to reconstruct cached metadata for %s", artifact);
          }
        }

        if (cachedMetadata == null) {
          continue;
        }

        FileArtifactValue filesystemMetadata;
        try {
          filesystemMetadata = outputMetadataStore.getOutputMetadata(artifact);
        } catch (FileNotFoundException ignored) {
          filesystemMetadata = null;
        } catch (IOException e) {
          // Ignore the cached metadata if we encountered an error when loading its counterpart from
          // the filesystem.
          logger.atWarning().withCause(e).log("Failed to load metadata for %s", artifact);
          continue;
        }

        // Filesystem metadata overrides the cached metadata.
        mergedFileMetadata.put(
            artifact, filesystemMetadata != null ? filesystemMetadata : cachedMetadata);
      }
    }

    return new CachedOutputMetadata(
        mergedFileMetadata.buildOrThrow(), mergedTreeMetadata.buildOrThrow());
  }

  private TreeArtifactValue constructProxyTreeMetadata(TreeArtifact parent)
      throws IOException, InterruptedException {
    TreeArtifactValue.Builder tree = TreeArtifactValue.newBuilder(parent);
    TreeArtifactValue.visitTree(
        parent.getPath(),
        (parentRelativePath, type, traversedSymlink) -> {
          if (type != Dirent.Type.DIRECTORY) {
            TreeFileArtifact child = TreeFileArtifact.createTreeOutput(parent, parentRelativePath);
            FileArtifactValue metadata = proxyMetadataFactory.createProxyMetadata(child);
            // visitTree() uses multiple threads and putChild() is not thread-safe
            synchronized (tree) {
              tree.putChild(child, metadata);
            }
          }
        });
    return tree.build();
  }

  /**
   * Checks whether {@code action} needs to be executed and returns a non-null {@link Token} if so.
   *
   * <p>The method checks if any of the action's inputs or outputs have changed. Returns a non-null
   * {@link Token} if the action needs to be executed, and null otherwise.
   *
   * <p>If this method returns non-null, indicating that the action will be executed, the {@code
   * outputMetadataStore} must have any cached metadata cleared so that it does not serve stale
   * metadata for the action's outputs after the action is executed.
   */
  // Note: the handler should only be used for DEPCHECKER events; there's no
  // guarantee it will be available for other events.
  @Nullable
  public Token getTokenIfNeedToExecute(
      Action action,
      @Nullable CachedInputs resolvedCacheArtifacts,
      Map<String, String> clientEnv,
      OutputPermissions outputPermissions,
      EventHandler handler,
      InputMetadataProvider inputMetadataProvider,
      OutputMetadataStore outputMetadataStore,
      String actionExecutionSalt,
      @Nullable OutputChecker outputChecker,
      boolean useArchivedTreeArtifacts)
      throws InterruptedException {
    // TODO(bazel-team): (2010) For RunfilesAction/SymlinkAction and similar actions that
    // produce only symlinks we should not check whether inputs are valid at all - all that matters
    // that inputs and outputs are still exist (and new inputs have not appeared). All other checks
    // are unnecessary. In other words, the only metadata we should check for them is file existence
    // itself.

    if (!cacheConfig.enabled()) {
      return new Token(action);
    }

    ActionCache.Entry entry = getCacheEntry(action);
    NestedSet<Artifact> actionInputs = action.getInputs();
    // Resolve action inputs from cache, if necessary.
    boolean inputsKnown = action.inputsKnown();
    if (!inputsKnown && resolvedCacheArtifacts != null) {
      // The action doesn't know its inputs, but the caller has a good idea of what they are.
      checkState(
          action.discoversInputs(),
          "Actions that don't know their inputs must discover them: %s",
          action);
      // When inputs are pruned, the action cache stores all used inputs. Otherwise, it only stores
      // discovered inputs.
      NestedSetBuilder<Artifact> actionInputsBuilder = NestedSetBuilder.stableOrder();
      if (entry == null || entry.isCorrupted() || !entry.prunedInputs()) {
        actionInputsBuilder.addTransitive(action.getMandatoryInputs());
      }
      actionInputs =
          actionInputsBuilder
              .addAll(resolvedCacheArtifacts.directInputs())
              .addAll(resolvedCacheArtifacts.schedulingDepInputs())
              .build();
    }

    CachedOutputMetadata cachedOutputMetadata = null;
    if (entry != null && !entry.isCorrupted() && cacheConfig.storeOutputMetadata()) {
      cachedOutputMetadata =
          loadCachedOutputMetadata(action, entry, inputMetadataProvider, outputMetadataStore);
    }

    Token token = new Token(action);
    if (mustExecute(
        action,
        entry,
        token,
        handler,
        inputMetadataProvider,
        outputMetadataStore,
        actionInputs,
        clientEnv,
        outputPermissions,
        actionExecutionSalt,
        cachedOutputMetadata,
        outputChecker,
        useArchivedTreeArtifacts)) {
      if (entry != null) {
        removeCacheEntry(action);
      }
      return token;
    }

    // Don't store pruned inputs in the action - it costs too much memory.
    if (!inputsKnown && !entry.prunedInputs()) {
      action.updateInputs(actionInputs);
    }

    // Inject cached output metadata if we have an action cache hit.
    if (cachedOutputMetadata != null) {
      cachedOutputMetadata.fileMetadata.forEach(outputMetadataStore::injectFile);
      cachedOutputMetadata.treeMetadata.forEach(outputMetadataStore::injectTree);
    }

    return null;
  }

  private boolean mustExecute(
      Action action,
      @Nullable ActionCache.Entry entry,
      Token token,
      EventHandler handler,
      InputMetadataProvider inputMetadataProvider,
      OutputMetadataStore outputMetadataStore,
      NestedSet<Artifact> actionInputs,
      Map<String, String> clientEnv,
      OutputPermissions outputPermissions,
      String actionExecutionSalt,
      @Nullable CachedOutputMetadata cachedOutputMetadata,
      @Nullable OutputChecker outputChecker,
      boolean useArchivedTreeArtifacts)
      throws InterruptedException {
    // Unconditional execution can be applied only for actions that are allowed to be executed.
    if (unconditionalExecution(action)) {
      reportUnconditionalExecution(handler, action);
      actionCache.accountMiss(MissReason.UNCONDITIONAL_EXECUTION);
      return true;
    }

    if (entry == null) {
      reportNewAction(handler, action);
      actionCache.accountMiss(MissReason.NOT_CACHED);
      return true;
    }

    if (entry.isCorrupted()) {
      reportCorruptedCacheEntry(handler, action);
      actionCache.accountMiss(MissReason.CORRUPTED_CACHE_ENTRY);
      return true;
    }

    String actionKey = action.getKey(actionKeyContext, inputMetadataProvider);
    token.actionKey = actionKey; // Save the action key for reuse in updateActionCache().

    ImmutableMap<String, String> effectiveEnvironment =
        computeEffectiveEnvironment(action, clientEnv);

    if (!isUpToDate(
        entry,
        action,
        token,
        actionKey,
        actionInputs,
        inputMetadataProvider,
        outputMetadataStore,
        cachedOutputMetadata,
        outputChecker,
        effectiveEnvironment,
        actionExecutionSalt,
        outputPermissions,
        useArchivedTreeArtifacts)) {
      reportDigestMismatch(handler, action);
      actionCache.accountMiss(MissReason.DIGEST_MISMATCH);
      return true;
    }

    actionCache.accountHit();
    return false;
  }

  private static FileArtifactValue getInputMetadataOrConstant(
      InputMetadataProvider inputMetadataProvider, Artifact artifact) throws IOException {
    FileArtifactValue metadata = inputMetadataProvider.getInputMetadata(artifact);
    return (metadata != null && artifact.isConstantMetadata())
        ? FileArtifactValue.ConstantMetadataValue.INSTANCE
        : metadata;
  }

  // TODO(ulfjack): It's unclear to me why we're ignoring all IOExceptions. In some cases, we want
  // to trigger a re-execution, so we should catch the IOException explicitly there. In others, we
  // should propagate the exception, because it is unexpected (e.g., bad file system state).
  @Nullable
  private static FileArtifactValue getInputMetadataMaybe(
      InputMetadataProvider inputMetadataProvider, Artifact artifact) {
    try {
      return getInputMetadataOrConstant(inputMetadataProvider, artifact);
    } catch (IOException e) {
      return null;
    }
  }

  // TODO(ulfjack): It's unclear to me why we're ignoring all IOExceptions. In some cases, we want
  // to trigger a re-execution, so we should catch the IOException explicitly there. In others, we
  // should propagate the exception, because it is unexpected (e.g., bad file system state).
  @Nullable
  private static FileArtifactValue getOutputMetadataMaybe(
      OutputMetadataStore outputMetadataStore, Artifact artifact) throws InterruptedException {
    checkArgument(!artifact.isTreeArtifact());
    try {
      return outputMetadataStore.getOutputMetadata(artifact);
    } catch (IOException e) {
      return null;
    }
  }

  @Nullable
  private static TreeArtifactValue getOutputTreeMetadataMaybe(
      OutputMetadataStore outputMetadataStore, TreeArtifact artifact) throws InterruptedException {
    try {
      return outputMetadataStore.getTreeArtifactValue(artifact);
    } catch (IOException e) {
      return null;
    }
  }

  /**
   * Cached discovered inputs partitioned into direct inputs (which need direct Skyframe edges) and
   * inputs tagged as beneath {@link Action#getSchedulingDependencies()}.
   */
  public record CachedInputs(
      ImmutableList<Artifact> directInputs, ImmutableList<Artifact> schedulingDepInputs) {
    public static final CachedInputs EMPTY =
        new CachedInputs(ImmutableList.of(), ImmutableList.of());
  }

  public void updateActionCache(
      Action action,
      Token token,
      InputMetadataProvider inputMetadataProvider,
      OutputMetadataStore outputMetadataStore,
      Map<String, String> clientEnv,
      OutputPermissions outputPermissions,
      String actionExecutionSalt,
      boolean useArchivedTreeArtifacts,
      ImmutableSet<Artifact> discoveredSchedulingDependencies)
      throws IOException, InterruptedException {
    checkState(cacheConfig.enabled(), "cache unexpectedly disabled, action: %s", action);
    Preconditions.checkArgument(token != null, "token unexpectedly null, action: %s", action);
    PathFragment key = token.cacheKey;
    if (actionCache.get(key) != null) {
      // This cache entry has already been updated by a shared action. We don't need to do it again.
      return;
    }
    ImmutableMap<String, String> effectiveEnvironment =
        computeEffectiveEnvironment(action, clientEnv);

    // We may already have the action key stored in the token if there was a previous (but out of
    // date) cache entry for this action. If not, there's no need to store the action key in the
    // token since we won't need it again.
    String actionKey = token.actionKey;
    if (actionKey == null) {
      actionKey = action.getKey(actionKeyContext, inputMetadataProvider);
    }

    var builder =
        new ActionCache.Entry.Builder(
                actionKey,
                action.discoversInputs(),
                effectiveEnvironment,
                actionExecutionSalt,
                outputPermissions,
                useArchivedTreeArtifacts)
            .setPrunedInputs(action.prunedInputs());

    for (Artifact output : action.getOutputs()) {
      // Remove old records from the cache if they used different key.
      PathFragment execPath = output.getExecPath();
      if (!key.equals(execPath)) {
        actionCache.remove(execPath);
      }
      if (!outputMetadataStore.artifactOmitted(output)) {
        if (output instanceof TreeArtifact parent) {
          TreeArtifactValue metadata = outputMetadataStore.getTreeArtifactValue(parent);
          builder.addOutputTree(parent, metadata, cacheConfig.storeOutputMetadata());
        } else {
          // Output files *must* exist and be accessible after successful action execution. Pass
          // the real metadata so remote or proxy metadata is saved even for constant-metadata
          // outputs (needed for --check_up_to_date on unconditional volatile actions as well as
          // cached reloads). Entry.Builder still hashes them with the constant sentinel so
          // volatile content changes do not trigger rebuilds.
          FileArtifactValue metadata = outputMetadataStore.getOutputMetadata(output);
          checkState(metadata != null);
          builder.addOutputFile(output, metadata, cacheConfig.storeOutputMetadata());
        }
      }
    }

    if (!action.discoversInputs()) {
      byte[] tokenInputDigest = token.getInputDigest();
      if (tokenInputDigest != null) {
        builder.setInputDigest(tokenInputDigest);
      } else {
        addInputMetadata(action, action.getInputs(), inputMetadataProvider, builder);
      }
    } else {
      ImmutableSet<Artifact> excludePathsFromActionCache =
          action.prunedInputs() ? ImmutableSet.of() : action.getMandatoryInputs().toSet();
      NestedSet<Artifact> schedulingDependencies = action.getSchedulingDependencies();
      boolean canTagSchedulingDeps =
          !discoveredSchedulingDependencies.isEmpty()
              && !schedulingDependencies.isEmpty()
              && !schedulingDependencies.isSingleton();

      for (Artifact input : action.getInputs().toList()) {
        FileArtifactValue metadata = getInputMetadataMaybe(inputMetadataProvider, input);
        if (!excludePathsFromActionCache.contains(input)) {
          boolean isSchedulingDep =
              canTagSchedulingDeps && discoveredSchedulingDependencies.contains(input);
          builder.addDiscoveredInputFile(input, metadata, isSchedulingDep);
        } else {
          builder.addInputFile(input, metadata);
        }
      }
    }

    actionCache.put(key, builder.build());
  }

  @Nullable
  public CachedInputs getCachedInputs(Action action, PackageRootResolver resolver)
      throws PackageRootResolver.PackageRootException, InterruptedException {
    ActionCache.Entry entry = getCacheEntry(action);
    if (entry == null || entry.isCorrupted() || !entry.discoversInputs()) {
      return CachedInputs.EMPTY;
    }

    List<PathFragment> outputs = new ArrayList<>();
    for (Artifact output : action.getOutputs()) {
      outputs.add(output.getExecPath());
    }

    // Note that this method may trigger a violation of the desirable invariant that getInputs()
    // is a superset of getMandatoryInputs(). See bug about an "action not in canonical form"
    // error message and the integration test test_crosstool_change_and_failure().
    Map<PathFragment, Artifact> allowedDerivedInputsMap = new HashMap<>();
    for (Artifact derivedInput : action.getAllowedDerivedInputs().toList()) {
      if (!derivedInput.isSourceArtifact()) {
        allowedDerivedInputsMap.put(derivedInput.getExecPath(), derivedInput);
      }
    }

    ImmutableList.Builder<Artifact> directArtifactsBuilder = ImmutableList.builder();
    List<PathFragment> unresolvedDirect =
        resolveDerivedOrCollectUnresolved(
            entry.getDirectDiscoveredInputPaths(),
            outputs,
            allowedDerivedInputsMap,
            directArtifactsBuilder);

    ImmutableList.Builder<Artifact> schedulingDepArtifactsBuilder = ImmutableList.builder();
    List<PathFragment> unresolvedSchedulingDeps =
        resolveDerivedOrCollectUnresolved(
            entry.getSchedulingDepDiscoveredInputPaths(),
            outputs,
            allowedDerivedInputsMap,
            schedulingDepArtifactsBuilder);

    if (!unresolvedDirect.isEmpty() || !unresolvedSchedulingDeps.isEmpty()) {
      Map<PathFragment, SourceArtifact> resolvedArtifacts =
          artifactResolver.resolveSourceArtifacts(
              Iterables.concat(unresolvedDirect, unresolvedSchedulingDeps), resolver);
      if (resolvedArtifacts == null) {
        // We are missing some dependencies. We need to rerun this update later.
        return null;
      }
      addResolvedSourceArtifacts(unresolvedDirect, resolvedArtifacts, directArtifactsBuilder);
      addResolvedSourceArtifacts(
          unresolvedSchedulingDeps, resolvedArtifacts, schedulingDepArtifactsBuilder);
    }

    return new CachedInputs(directArtifactsBuilder.build(), schedulingDepArtifactsBuilder.build());
  }

  private static List<PathFragment> resolveDerivedOrCollectUnresolved(
      ImmutableList<PathFragment> cachedPaths,
      List<PathFragment> outputs,
      Map<PathFragment, Artifact> allowedDerivedInputsMap,
      ImmutableList.Builder<Artifact> resolvedArtifacts) {
    List<PathFragment> unresolvedPaths = new ArrayList<>();
    for (PathFragment execPath : cachedPaths) {
      // Code assumes that action has only 1-2 outputs and ArrayList.contains() will be most
      // efficient.
      if (outputs.contains(execPath)) {
        continue;
      }
      Artifact artifact = allowedDerivedInputsMap.get(execPath);
      if (artifact != null) {
        resolvedArtifacts.add(artifact);
      } else {
        // Remember this execPath, we will try to resolve it as a source artifact.
        unresolvedPaths.add(execPath);
      }
    }
    return unresolvedPaths;
  }

  private static void addResolvedSourceArtifacts(
      List<PathFragment> unresolvedPaths,
      Map<PathFragment, SourceArtifact> resolvedArtifacts,
      ImmutableList.Builder<Artifact> artifactsBuilder) {
    for (PathFragment execPath : unresolvedPaths) {
      Artifact artifact = resolvedArtifacts.get(execPath);
      // If PathFragment cannot be resolved into the artifact, ignore it. This could happen if the
      // rule has changed and the action no longer depends on, e.g., an additional source file in a
      // separate package and that package is no longer referenced anywhere else. It is safe to
      // ignore such paths because dependency checker would identify changes in inputs (ignored path
      // was used before) and will force action execution.
      if (artifact != null) {
        artifactsBuilder.add(artifact);
      }
    }
  }

  /**
   * Only call if action requires execution because there was a failure to record action cache hit
   */
  public Token getTokenUnconditionallyAfterFailureToRecordActionCacheHit(
      Action action,
      @Nullable CachedInputs resolvedCacheArtifacts,
      Map<String, String> clientEnv,
      OutputPermissions outputPermissions,
      EventHandler handler,
      InputMetadataProvider inputMetadataProvider,
      OutputMetadataStore outputMetadataStore,
      String actionExecutionSalt,
      @Nullable OutputChecker outputChecker,
      boolean useArchivedTreeArtifacts)
      throws InterruptedException {
    if (action != null) {
      removeCacheEntry(action);
    }
    return getTokenIfNeedToExecute(
        action,
        resolvedCacheArtifacts,
        clientEnv,
        outputPermissions,
        handler,
        inputMetadataProvider,
        outputMetadataStore,
        actionExecutionSalt,
        outputChecker,
        useArchivedTreeArtifacts);
  }

  public void addCacheCheckSemaphoreWaitTime(long waitTimeMs) {
    totalCacheCheckSemaphoreWaitMillis.addAndGet(waitTimeMs);
  }

  public long getTotalCacheCheckSemaphoreWaitMillis() {
    return totalCacheCheckSemaphoreWaitMillis.get();
  }

  /**
   * In most cases, this method should not be called directly - reportXXX() methods should be used
   * instead. This is done to avoid cost associated with building the message.
   */
  private static void reportRebuild(@Nullable EventHandler handler, Action action, String message) {
    // For RunfilesTreeAction, do not report rebuild.
    if (handler != null) {
      handler.handle(
          Event.of(
              EventKind.DEPCHECKER,
              null,
              "Executing " + action.prettyPrint() + ": " + message + "."));
    }
  }

  private static void reportUnconditionalExecution(@Nullable EventHandler handler, Action action) {
    reportRebuild(handler, action, "unconditional execution is requested");
  }

  private static void reportDigestMismatch(@Nullable EventHandler handler, Action action) {
    reportRebuild(handler, action, "action changed since cached execution");
  }

  private static void reportNewAction(@Nullable EventHandler handler, Action action) {
    reportRebuild(handler, action, "no entry in the cache (action is new)");
  }

  private static void reportCorruptedCacheEntry(@Nullable EventHandler handler, Action action) {
    reportRebuild(handler, action, "cache entry is corrupted");
  }

  /** Wrapper for all context needed by the ActionCacheChecker to handle a single action. */
  public static final class Token {

    /** The primary output's path, used as the key for {@link ActionCache} . */
    private final PathFragment cacheKey;

    /** The result of calling {@link Action#getKey}, or {@code null} if it was not called. */
    @Nullable private String actionKey;

    /**
     * The digest of the action's input metadata, computed during the {@code isUpToDate} check, or
     * {@code null} if it was not computed.
     *
     * <p>Only populated for actions that do not discover inputs, whose input set cannot change
     * between the cache check and {@link ActionCacheChecker#updateActionCache}. It is {@code null}
     * whenever the check short-circuited before hashing inputs (an absent, corrupted or untrusted
     * entry, or unconditional execution), in which case the inputs are traversed again.
     *
     * <p>Declared {@code volatile} because a Skyframe restart may run the check and the subsequent
     * cache update on different threads.
     */
    @Nullable private volatile byte[] inputDigest;

    private Token(Action action) {
      this.cacheKey = action.getPrimaryOutput().getExecPath();
    }

    @Nullable
    byte[] getInputDigest() {
      return inputDigest;
    }

    void setInputDigest(byte[] inputDigest) {
      this.inputDigest = inputDigest;
    }
  }

}
