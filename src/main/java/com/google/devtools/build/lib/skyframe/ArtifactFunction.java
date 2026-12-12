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
package com.google.devtools.build.lib.skyframe;

import static com.google.devtools.build.lib.skyframe.SkyValueRetrieverUtils.retrieveRemoteSkyValue;

import com.google.common.base.MoreObjects;
import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.collect.ImmutableSet;
import com.google.devtools.build.lib.actions.ActionAnalysisMetadata;
import com.google.devtools.build.lib.actions.ActionExecutionException;
import com.google.devtools.build.lib.actions.ActionLookupData;
import com.google.devtools.build.lib.actions.ActionLookupKey;
import com.google.devtools.build.lib.actions.ActionLookupValue;
import com.google.devtools.build.lib.actions.ActionTemplate;
import com.google.devtools.build.lib.actions.ActionTemplateOutputEvent;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.Artifact.DerivedArtifact;
import com.google.devtools.build.lib.actions.Artifact.TreeArtifact;
import com.google.devtools.build.lib.actions.Artifact.TreeFileArtifact;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.FileStateValue.RegularFileStateValueWithMetadata;
import com.google.devtools.build.lib.actions.FileValue;
import com.google.devtools.build.lib.bugreport.BugReport;
import com.google.devtools.build.lib.cmdline.Label;
import com.google.devtools.build.lib.events.Event;
import com.google.devtools.build.lib.server.FailureDetails.Execution;
import com.google.devtools.build.lib.server.FailureDetails.Execution.Code;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.skyframe.ActionTemplateExpansionValue.ActionTemplateExpansionKey;
import com.google.devtools.build.lib.skyframe.RecursiveFilesystemTraversalFunction.RecursiveFilesystemTraversalException;
import com.google.devtools.build.lib.skyframe.RecursiveFilesystemTraversalValue.ResolvedFile;
import com.google.devtools.build.lib.skyframe.TraversalRequest.DirectTraversalRoot;
import com.google.devtools.build.lib.skyframe.serialization.SkyValueRetriever;
import com.google.devtools.build.lib.skyframe.serialization.SkyValueRetriever.SerializableSkyKeyComputeState;
import com.google.devtools.build.lib.skyframe.serialization.analysis.SkycacheReaderDepsProvider;
import com.google.devtools.build.lib.util.DetailedExitCode;
import com.google.devtools.build.lib.util.Fingerprint;
import com.google.devtools.build.lib.vfs.DetailedIOException;
import com.google.devtools.build.lib.vfs.Dirent;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.OutputService.ActionFileSystemType;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.RootedPath;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.vfs.XattrProvider;
import com.google.devtools.build.skyframe.SkyFunction;
import com.google.devtools.build.skyframe.SkyFunctionException;
import com.google.devtools.build.skyframe.SkyFunctionException.Transience;
import com.google.devtools.build.skyframe.SkyKey;
import com.google.devtools.build.skyframe.SkyValue;
import com.google.devtools.build.skyframe.SkyframeLookupResult;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collection;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.function.Supplier;
import javax.annotation.Nullable;

/**
 * A builder of values for {@link Artifact} keys when the key is not a simple generated artifact. To
 * save memory, ordinary generated artifacts (non-runfiles, non-tree) have their metadata accessed
 * directly from the corresponding {@link ActionExecutionValue}. This SkyFunction is therefore only
 * usable for source, runfiles trees and tree artifacts.
 */
public final class ArtifactFunction implements SkyFunction {

  private final Supplier<ActionFileSystemType> actionFileSystemType;
  private final MetadataConsumerForMetrics sourceArtifactsSeen;
  private final XattrProvider xattrProvider;
  private final SkyframeActionExecutor actionExecutor;
  private final Supplier<SkycacheReaderDepsProvider> cachingDependenciesSupplier;

  /** A {@link SkyValue} representing a missing input file. */
  public static final class MissingArtifactValue implements SkyValue {
    private final DetailedExitCode detailedExitCode;

    private MissingArtifactValue(Artifact missingArtifact) {
      FailureDetail failureDetail =
          FailureDetail.newBuilder()
              .setMessage(constructErrorMessage(missingArtifact, "missing input file"))
              .setExecution(Execution.newBuilder().setCode(Code.SOURCE_INPUT_MISSING))
              .build();
      this.detailedExitCode = DetailedExitCode.of(failureDetail);
    }

    DetailedExitCode getDetailedExitCode() {
      return detailedExitCode;
    }

    @Override
    public String toString() {
      return MoreObjects.toStringHelper(this).add("detailedExitCode", detailedExitCode).toString();
    }
  }

  public ArtifactFunction(
      Supplier<ActionFileSystemType> actionFileSystemType,
      MetadataConsumerForMetrics sourceArtifactsSeen,
      XattrProvider xattrProvider,
      SkyframeActionExecutor actionExecutor,
      Supplier<SkycacheReaderDepsProvider> cachingDependenciesSupplier) {
    this.actionFileSystemType = actionFileSystemType;
    this.sourceArtifactsSeen = sourceArtifactsSeen;
    this.xattrProvider = xattrProvider;
    this.actionExecutor = actionExecutor;
    this.cachingDependenciesSupplier = cachingDependenciesSupplier;
  }

  @Nullable
  @Override
  public SkyValue compute(SkyKey skyKey, Environment env)
      throws ArtifactFunctionException, InterruptedException {
    Artifact artifact = (Artifact) skyKey;

    if (!artifact.hasKnownGeneratingAction()) {
      // If the artifact has no known generating action, it is a source artifact and is never cached
      // remotely.
      return createSourceValue(artifact, env);
    }

    Artifact.DerivedArtifact derivedArtifact = (DerivedArtifact) artifact;

    SkycacheReaderDepsProvider remoteCachingDependencies = cachingDependenciesSupplier.get();
    if (remoteCachingDependencies.mode().isRetrievalEnabled()
        && !remoteCachingDependencies.getSkycacheAnalysisOnly()
        && !actionExecutor.shouldSkipRetrieval(derivedArtifact.getGeneratingActionKey())) {
      switch (retrieveRemoteSkyValue(
          artifact, env, remoteCachingDependencies, SerializableSkyKeyComputeState::new)) {
        case SkyValueRetriever.Restart unused:
          return null;
        case SkyValueRetriever.RetrievedValue v:
          return v.value();
        case SkyValueRetriever.NoCachedData unused:
          break;
      }
    }

    ArtifactDependencies artifactDependencies =
        ArtifactDependencies.discoverDependencies(
            derivedArtifact,
            env,
            /* crashIfActionOwnerMissing= */ !remoteCachingDependencies
                .mode()
                .isRetrievalEnabled());
    if (artifactDependencies == null) {
      return null;
    }

    // If the action is an ActionTemplate, we need to expand the ActionTemplate into concrete
    // actions, execute those actions in parallel and then aggregate the action execution results.
    ActionTemplate<?> actionTemplate = artifactDependencies.maybeGetTemplateActionForTreeArtifact();
    if (actionTemplate != null) {
      if (!actionFileSystemType.get().inMemoryFileSystem()) {
        mkdirForTreeArtifact(artifact, env, actionTemplate);
      }
      var result = createTreeArtifactValueFromActionKey(artifactDependencies, env);
      if (result == null) {
        return null;
      }
      if (actionFileSystemType.get().shouldDoEagerActionPrep()) {
        deleteStaleTemplateOutputs(artifact, result, env, actionTemplate);
      }
      SkyValueRetrieverUtils.tryUploadAsync(remoteCachingDependencies, artifact, result, env);
      env.getListener().post(new ActionTemplateOutputEvent(artifact, result));
      return result;
    }

    ActionLookupData generatingActionKey = derivedArtifact.getGeneratingActionKey();
    ActionExecutionValue actionValue = (ActionExecutionValue) env.getValue(generatingActionKey);
    if (actionValue == null) {
      return null;
    }

    Preconditions.checkState(
        artifact.isTreeArtifact(),
        "'%s' used as a key for ArtifactFunction is not a tree artifact or a source artifact",
        artifact);

    // We got a request for the whole tree artifact. We can just return the associated
    // TreeArtifactValue.
    var result = Preconditions.checkNotNull(actionValue.getTreeArtifactValue(artifact), artifact);
    SkyValueRetrieverUtils.tryUploadAsync(remoteCachingDependencies, artifact, result, env);
    return result;
  }

  private static void mkdirForTreeArtifact(
      Artifact artifact, Environment env, ActionTemplate<?> actionForFailure)
      throws ArtifactFunctionException {
    try {
      artifact.getPath().createDirectoryAndParents();
    } catch (IOException e) {
      throw templateOutputDirectoryException(
          "Failed to create output directory for TreeArtifact",
          Code.TREE_ARTIFACT_DIRECTORY_CREATION_FAILURE,
          artifact,
          env,
          actionForFailure,
          e);
    }
  }

  /**
   * Deletes all entries in the output directory of an action template that aren't children of the
   * given value, such as the outputs of a previous expansion.
   */
  private static void deleteStaleTemplateOutputs(
      Artifact artifact,
      TreeArtifactValue value,
      Environment env,
      ActionTemplate<?> actionForFailure)
      throws ArtifactFunctionException {
    var treeDir = artifact.getPath();
    try {
      // With the remote action file system, the directory may not exist locally.
      if (!treeDir.isDirectory(Symlinks.NOFOLLOW)) {
        return;
      }
      // Maps each directory relative to the tree to the names of the entries expected in it.
      var expectedEntries = new HashMap<PathFragment, Set<String>>();
      for (TreeFileArtifact child : value.getChildren()) {
        var path = child.getParentRelativePath();
        while (!path.isEmpty()
            && expectedEntries
                .computeIfAbsent(path.getParentDirectory(), unused -> new HashSet<>())
                .add(path.getBaseName())) {
          path = path.getParentDirectory();
        }
      }
      deleteStaleEntries(treeDir, PathFragment.EMPTY_FRAGMENT, expectedEntries);
    } catch (IOException e) {
      throw templateOutputDirectoryException(
          "Failed to delete stale outputs in TreeArtifact",
          Code.ACTION_OUTPUTS_DELETION_FAILURE,
          artifact,
          env,
          actionForFailure,
          e);
    }
  }

  private static void deleteStaleEntries(
      Path dir, PathFragment relativeDir, Map<PathFragment, Set<String>> expectedEntries)
      throws IOException {
    Set<String> expectedNames = expectedEntries.getOrDefault(relativeDir, ImmutableSet.of());
    Collection<Dirent> dirents = dir.readdir(Symlinks.NOFOLLOW);
    var unexpectedDirents = new ArrayList<Dirent>();
    for (var dirent : dirents) {
      var name = dirent.getName();
      if (expectedNames.contains(name)) {
        visitExpectedEntry(
            dir.getChild(name), relativeDir.getChild(name), dirent.getType(), expectedEntries);
      } else {
        unexpectedDirents.add(dirent);
      }
    }
    if (unexpectedDirents.isEmpty()) {
      return;
    }
    Map<Long, String> respelledNames =
        dir.getFileSystem().mayBeCaseOrNormalizationInsensitive()
            ? findRespelledNames(dir, expectedNames, dirents)
            : ImmutableMap.of();
    if (respelledNames == null) {
      // It's unknown which entries are expected entries listed under a different spelling.
      return;
    }
    for (var dirent : unexpectedDirents) {
      var path = dir.getChild(dirent.getName());
      String expectedName =
          respelledNames.isEmpty()
              ? null
              : respelledNames.get(path.stat(Symlinks.NOFOLLOW).getNodeId());
      if (expectedName != null) {
        visitExpectedEntry(
            path, relativeDir.getChild(expectedName), dirent.getType(), expectedEntries);
      } else {
        path.deleteTree();
      }
    }
  }

  private static void visitExpectedEntry(
      Path path,
      PathFragment relativePath,
      Dirent.Type type,
      Map<PathFragment, Set<String>> expectedEntries)
      throws IOException {
    if (!expectedEntries.containsKey(relativePath)) {
      // An expected file.
      return;
    }
    if (type == Dirent.Type.DIRECTORY) {
      deleteStaleEntries(path, relativePath, expectedEntries);
    } else {
      path.deleteTree();
    }
  }

  /**
   * Returns the expected names of entries that exist but are listed under a different spelling,
   * which happens on a case- or normalization-insensitive file system, keyed by node ID. Returns
   * null if there are such entries, but the file system doesn't provide node IDs.
   */
  @Nullable
  private static Map<Long, String> findRespelledNames(
      Path dir, Set<String> expectedNames, Collection<Dirent> dirents) throws IOException {
    var unlistedNames = new HashSet<>(expectedNames);
    for (var dirent : dirents) {
      unlistedNames.remove(dirent.getName());
    }
    var respelledNames = new HashMap<Long, String>();
    for (var name : unlistedNames) {
      FileStatus status = dir.getChild(name).statIfFound(Symlinks.NOFOLLOW);
      if (status == null) {
        continue;
      }
      // TODO(fmeum): Add support for Windows.
      if (status.getNodeId() == -1) {
        return null;
      }
      respelledNames.put(status.getNodeId(), name);
    }
    return respelledNames;
  }

  private static ArtifactFunctionException templateOutputDirectoryException(
      String message,
      Code code,
      Artifact artifact,
      Environment env,
      ActionTemplate<?> actionForFailure,
      IOException e) {
    String errorMessage =
        String.format("%s %s: %s", message, artifact.getExecPath(), e.getMessage());
    env.getListener().handle(Event.error(actionForFailure.getOwner().getLocation(), errorMessage));
    // We could throw this as an IOException and expect our callers to catch and reprocess it,
    // but we know the action at fault, so we should be in charge.
    DetailedExitCode detailedExitCode =
        DetailedExitCode.of(
            FailureDetail.newBuilder()
                .setMessage(errorMessage)
                .setExecution(Execution.newBuilder().setCode(code))
                .build());
    return new ArtifactFunctionException(
        new ActionExecutionException(errorMessage, e, actionForFailure, false, detailedExitCode));
  }

  @Nullable
  private static TreeArtifactValue createTreeArtifactValueFromActionKey(
      ArtifactDependencies artifactDependencies, Environment env) throws InterruptedException {
    // Request the list of expanded action keys from the ActionTemplate.
    ImmutableList<ActionLookupData> expandedActionExecutionKeys =
        artifactDependencies.getActionTemplateExpansionKeys(env);
    if (expandedActionExecutionKeys == null) {
      return null; // The expanded actions are not yet available.
    }

    SkyframeLookupResult expandedActionValues =
        env.getValuesAndExceptions(expandedActionExecutionKeys);
    if (env.valuesMissing()) {
      return null; // The execution values of the expanded actions are not yet all available.
    }

    // Aggregate the metadata for individual TreeFileArtifacts into a TreeArtifactValue for the
    // parent TreeArtifact.
    TreeArtifact parent = (TreeArtifact) artifactDependencies.artifact;
    TreeArtifactValue.Builder treeBuilder = TreeArtifactValue.newBuilder(parent);

    for (ActionLookupData actionKey : expandedActionExecutionKeys) {
      boolean sawTreeChild = false;
      ActionExecutionValue actionExecutionValue =
          (ActionExecutionValue) expandedActionValues.get(actionKey);
      if (actionExecutionValue == null) {
        return null;
      }

      for (Map.Entry<Artifact, FileArtifactValue> entry :
          actionExecutionValue.getAllFileValues().entrySet()) {
        Artifact artifact = entry.getKey();
        Preconditions.checkState(
            artifact.hasParent(),
            "Parentless artifact %s found in ActionExecutionValue for %s: %s %s",
            artifact,
            actionKey,
            actionExecutionValue,
            artifactDependencies);

        if (artifact.getParent().equals(parent)) {
          sawTreeChild = true;
          treeBuilder.putChild((TreeFileArtifact) artifact, entry.getValue());
        }
      }

      Preconditions.checkState(
          sawTreeChild,
          "Action denoted by %s does not output any TreeFileArtifacts from %s",
          actionKey,
          artifactDependencies);
    }

    return treeBuilder.build();
  }

  @Nullable
  private SkyValue createSourceValue(Artifact artifact, Environment env)
      throws InterruptedException, ArtifactFunctionException {
    RootedPath path = artifact.getRootedPath();
    SkyKey fileSkyKey = FileValue.key(path);
    FileValue fileValue;
    try {
      fileValue = (FileValue) env.getValueOrThrow(fileSkyKey, IOException.class);
    } catch (DetailedIOException e) {
      throw new ArtifactFunctionException(
          SourceArtifactException.createdDetailed(artifact, e), Transience.PERSISTENT);
    } catch (IOException e) {
      throw new ArtifactFunctionException(
          SourceArtifactException.create(artifact, e), Transience.PERSISTENT);
    }
    if (fileValue == null) {
      return null;
    }
    if (!fileValue.exists()) {
      return new MissingArtifactValue(artifact);
    }
    if (fileValue.realFileStateValue()
        instanceof RegularFileStateValueWithMetadata valueWithMetadata) {
      var metadata = valueWithMetadata.getMetadata();
      sourceArtifactsSeen.accumulate(metadata);
      return metadata;
    }

    if (fileValue.isDirectory()) {
      env.getListener().post(SourceDirectoryEvent.create(artifact.getExecPath()));
    }

    if (!fileValue.isDirectory() || !TrackSourceDirectoriesFlag.trackSourceDirectories()) {
      FileArtifactValue metadata;
      try {
        metadata = FileArtifactValue.createForSourceArtifact(artifact, fileValue, xattrProvider);
      } catch (IOException e) {
        throw new ArtifactFunctionException(
            SourceArtifactException.create(artifact, e), Transience.TRANSIENT);
      }
      sourceArtifactsSeen.accumulate(metadata);
      return metadata;
    }
    // For directory artifacts that are not Filesets, we initiate a directory traversal here, and
    // compute a hash from the directory structure.
    // We rely on the guarantees of RecursiveFilesystemTraversalFunction for correctness.
    //
    // This approach may have unexpected interactions with --package_path. In particular, the exec
    // root is set up from the loading / analysis phase, and it is now too late to change it;
    // therefore, this may traverse a different set of files depending on which targets are built
    // at the same time and what the package-path layout is (this may be moot if there is only one
    // entry). Or this may return a set of files that's inconsistent with those actually available
    // to the action (for local execution).
    //
    // In the future, we need to make this result the source of truth for the files available to
    // the action so that we at least have consistency.
    TraversalRequest request =
        DirectoryArtifactTraversalRequest.create(
            DirectTraversalRoot.forRootedPath(path),
            /* skipTestingForSubpackage= */ true,
            artifact);
    RecursiveFilesystemTraversalValue value;
    try {
      value =
          (RecursiveFilesystemTraversalValue)
              env.getValueOrThrow(request, RecursiveFilesystemTraversalException.class);
    } catch (RecursiveFilesystemTraversalException e) {
      // Use a switch to guarantee that if a new type is added, this stops compiling.
      switch (e.getType()) {
        case DANGLING_SYMLINK:
        case FILE_OPERATION_FAILURE:
        case SYMLINK_CYCLE_OR_INFINITE_EXPANSION:
        case CANNOT_TRAVERSE_SOURCE_DIRECTORY:
        case CANNOT_CROSS_PACKAGE_BOUNDARY:
          throw new ArtifactFunctionException(
              SourceArtifactException.create(artifact, e), Transience.PERSISTENT);
        case INCONSISTENT_FILESYSTEM:
        case DETAILED_IO_EXCEPTION:
          throw new ArtifactFunctionException(
              SourceArtifactException.create(artifact, e), Transience.TRANSIENT);
        case GENERATED_PATH_CONFLICT:
          throw new IllegalStateException(
              String.format(
                  "Generated conflict in source tree: %s %s %s", artifact, fileValue, request),
              e);
      }
      throw new IllegalStateException("Can't get here", e);
    }
    if (value == null) {
      return null;
    }
    Fingerprint fp = new Fingerprint();
    for (ResolvedFile file : value.getTransitiveFiles().toList()) {
      fp.addString(file.getNameInSymlinkTree().getPathString());
      fp.addBytes(file.getMetadata().getDigest());
    }
    return FileArtifactValue.createForDirectoryWithHash(fp.digestAndReset());
  }

  @Override
  public String extractTag(SkyKey skyKey) {
    return Label.print(((Artifact) skyKey).getOwner());
  }

  @Nullable
  public static ActionLookupValue getActionLookupValue(
      ActionLookupKey actionLookupKey,
      SkyFunction.Environment env,
      boolean crashIfActionOwnerMissing)
      throws InterruptedException {
    ActionLookupValue value = (ActionLookupValue) env.getValue(actionLookupKey);
    if (value == null) {
      Preconditions.checkState(
          actionLookupKey == CoverageReportValue.COVERAGE_REPORT_KEY || !crashIfActionOwnerMissing,
          "Not-yet-present artifact owner: %s",
          actionLookupKey.getCanonicalName());
      return null;
    }
    return value;
  }

  private static final class ArtifactFunctionException extends SkyFunctionException {
    ArtifactFunctionException(ActionExecutionException e) {
      super(e, Transience.TRANSIENT);
    }

    ArtifactFunctionException(SourceArtifactException e, Transience transience) {
      super(e, transience);
    }
  }

  private static String constructErrorMessage(Artifact artifact, String error) {
    Label ownerLabel = artifact.getOwner();
    if (ownerLabel == null || ownerLabel.getName().equals(".")) {
      // Discovered inputs may not have an owner. Directory source artifacts may be owned by a label
      // ':.' which will crash toPathFragment below.
      return String.format("%s '%s'", error, artifact.getExecPathString());
    }

    PathFragment labelFragment = ownerLabel.toPathFragment();
    if (ownerLabel.getRepository().isMain()) {
      if (labelFragment.equals(artifact.getExecPath())) {
        // No additional useful information from path.
        return String.format("%s '%s'", error, ownerLabel);
      }
    } else if (ownerLabel
        .getRepository()
        .getExecPath()
        .getRelative(labelFragment)
        .equals(artifact.getExecPath())) {
      return String.format("%s '%s'", error, ownerLabel);
    }

    // TODO(bazel-team): when is this hit?
    BugReport.sendBugReport(
        new IllegalStateException("Unexpected special owner? " + artifact + ", " + ownerLabel));
    return String.format("%s '%s', owner: '%s'", error, artifact.getExecPathString(), ownerLabel);
  }

  /** Describes dependencies of derived artifacts. */
  public static final class ArtifactDependencies {
    private final DerivedArtifact artifact;
    private final ActionLookupValue actionLookupValue;

    private ArtifactDependencies(DerivedArtifact artifact, ActionLookupValue actionLookupValue) {
      this.artifact = artifact;
      this.actionLookupValue = actionLookupValue;
    }

    /**
     * Constructs an {@link ArtifactDependencies} for the provided {@code derivedArtifact}. Returns
     * {@code null} if any dependencies are not yet ready.
     */
    @Nullable
    public static ArtifactDependencies discoverDependencies(
        Artifact.DerivedArtifact derivedArtifact,
        SkyFunction.Environment env,
        boolean crashIfActionOwnerMissing)
        throws InterruptedException {

      ActionLookupData generatingActionKey = derivedArtifact.getGeneratingActionKey();
      ActionLookupValue actionLookupValue =
          ArtifactFunction.getActionLookupValue(
              generatingActionKey.getActionLookupKey(), env, crashIfActionOwnerMissing);
      if (actionLookupValue == null) {
        return null;
      }

      return new ArtifactDependencies(derivedArtifact, actionLookupValue);
    }

    public boolean isTemplateActionForTreeArtifact() {
      return maybeGetTemplateActionForTreeArtifact() != null;
    }

    @Nullable
    ActionTemplate<?> maybeGetTemplateActionForTreeArtifact() {
      if (!artifact.isTreeArtifact()) {
        return null;
      }
      ActionAnalysisMetadata result =
          actionLookupValue.getActions().get(artifact.getGeneratingActionKey().getActionIndex());
      return result instanceof ActionTemplate ? (ActionTemplate<?>) result : null;
    }

    /**
     * Returns action template expansion keys or {@code null} if that information is unavailable.
     *
     * <p>Must only be called if {@link #isTemplateActionForTreeArtifact} returns {@code true}.
     */
    @Nullable
    public ImmutableList<ActionLookupData> getActionTemplateExpansionKeys(
        SkyFunction.Environment env) throws InterruptedException {
      Preconditions.checkState(
          isTemplateActionForTreeArtifact(), "Action is unexpectedly non-template: %s", this);
      ActionTemplateExpansionKey key =
          ActionTemplateExpansionValue.key(
              artifact.getArtifactOwner(), artifact.getGeneratingActionKey().getActionIndex());
      ActionTemplateExpansionValue value = (ActionTemplateExpansionValue) env.getValue(key);
      if (value == null) {
        return null;
      }
      return value.getGeneratingActionKeys(artifact);
    }

    @Override
    public String toString() {
      return MoreObjects.toStringHelper(this)
          .add("artifact", artifact)
          .add("generatingActionKey", artifact.getGeneratingActionKey())
          .add("actionLookupValue", actionLookupValue)
          .toString();
    }
  }

  /** An {@link Exception} thrown representing a source input {@link IOException}. */
  public static final class SourceArtifactException extends Exception implements DetailedException {
    private final DetailedExitCode detailedExitCode;

    private SourceArtifactException(DetailedExitCode detailedExitCode, Exception e) {
      super(detailedExitCode.getFailureDetail().getMessage(), e);
      this.detailedExitCode = detailedExitCode;
    }

    private static SourceArtifactException create(Artifact artifact, IOException e) {
      DetailedExitCode detailedExitCode =
          DetailedExitCode.of(
              FailureDetail.newBuilder()
                  .setMessage(
                      constructErrorMessage(artifact, "error reading file") + ": " + e.getMessage())
                  .setExecution(Execution.newBuilder().setCode(Code.SOURCE_INPUT_IO_EXCEPTION))
                  .build());
      return new SourceArtifactException(detailedExitCode, e);
    }

    private static SourceArtifactException createdDetailed(
        Artifact artifact, DetailedIOException e) {
      FailureDetail failureDetailWithUpdatedErrorMessage =
          e.getDetailedExitCode().getFailureDetail().toBuilder()
              .setMessage(
                  constructErrorMessage(
                      artifact,
                      "error reading file: "
                          + e.getDetailedExitCode().getFailureDetail().getMessage()))
              .build();
      return new SourceArtifactException(
          DetailedExitCode.of(failureDetailWithUpdatedErrorMessage), e);
    }

    private static SourceArtifactException create(
        Artifact artifact, RecursiveFilesystemTraversalException e) {
      FailureDetail failureDetail =
          FailureDetail.newBuilder()
              .setMessage(
                  constructErrorMessage(artifact, "error traversing directory")
                      + ": "
                      + e.getMessage())
              .setExecution(Execution.newBuilder().setCode(Code.SOURCE_INPUT_IO_EXCEPTION))
              .build();
      return new SourceArtifactException(DetailedExitCode.of(failureDetail), e);
    }

    @Override
    public DetailedExitCode getDetailedExitCode() {
      return detailedExitCode;
    }
  }

  /**
   * Key for depending on all files under a source directory. Only requested when {@linkplain
   * TrackSourceDirectoriesFlag tracking source directories}.
   */
  public static final class DirectoryArtifactTraversalRequest extends TraversalRequest {

    private static final SkyKeyInterner<DirectoryArtifactTraversalRequest> interner =
        SkyKey.newInterner();

    private static DirectoryArtifactTraversalRequest create(
        DirectTraversalRoot root, boolean skipTestingForSubpackage, Artifact artifact) {
      return interner.intern(
          new DirectoryArtifactTraversalRequest(root, skipTestingForSubpackage, artifact));
    }

    private final DirectTraversalRoot root;
    private final boolean skipTestingForSubpackage;
    private final Artifact artifact;

    private DirectoryArtifactTraversalRequest(
        DirectTraversalRoot root, boolean skipTestingForSubpackage, Artifact artifact) {
      this.root = root;
      this.skipTestingForSubpackage = skipTestingForSubpackage;
      this.artifact = artifact;
    }

    @Override
    public DirectTraversalRoot root() {
      return root;
    }

    @Override
    protected boolean isRootGenerated() {
      return false;
    }

    @Override
    protected boolean strictOutputFiles() {
      return true;
    }

    @Override
    protected boolean skipTestingForSubpackage() {
      return skipTestingForSubpackage;
    }

    @Override
    protected boolean emitEmptyDirectoryNodes() {
      return true;
    }

    @Override
    protected String errorInfo() {
      return "Directory artifact " + artifact.prettyPrint();
    }

    @Override
    protected TraversalRequest duplicateWithOverrides(
        DirectTraversalRoot newRoot, boolean newSkipTestingForSubpackage) {
      return create(newRoot, newSkipTestingForSubpackage, artifact);
    }

    @Override
    public SkyKeyInterner<DirectoryArtifactTraversalRequest> getSkyKeyInterner() {
      return interner;
    }

    @Override
    public int hashCode() {
      // Artifact is only for error info and not considered in hash code or equality.
      return root.hashCode() * 31 + Boolean.hashCode(skipTestingForSubpackage);
    }

    @Override
    public boolean equals(Object o) {
      if (this == o) {
        return true;
      }
      if (!(o instanceof DirectoryArtifactTraversalRequest other)) {
        return false;
      }
      // Artifact is only for error info and not considered in hash code or equality.
      return root.equals(other.root) && skipTestingForSubpackage == other.skipTestingForSubpackage;
    }
  }
}
