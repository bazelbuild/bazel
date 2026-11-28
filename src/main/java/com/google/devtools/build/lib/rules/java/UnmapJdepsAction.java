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

package com.google.devtools.build.lib.rules.java;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.collect.Iterables;
import com.google.devtools.build.lib.actions.ActionExecutionContext;
import com.google.devtools.build.lib.actions.ActionKeyContext;
import com.google.devtools.build.lib.actions.ActionOwner;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.CommandLineExpansionException;
import com.google.devtools.build.lib.actions.EnvironmentalExecException;
import com.google.devtools.build.lib.actions.ExecException;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.analysis.RuleContext;
import com.google.devtools.build.lib.analysis.actions.AbstractFileWriteAction;
import com.google.devtools.build.lib.analysis.actions.StrippingPathMapper;
import com.google.devtools.build.lib.collect.nestedset.NestedSet;
import com.google.devtools.build.lib.collect.nestedset.NestedSetBuilder;
import com.google.devtools.build.lib.collect.nestedset.Order;
import com.google.devtools.build.lib.concurrent.ThreadSafety.Immutable;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.server.FailureDetails.JavaCompile;
import com.google.devtools.build.lib.server.FailureDetails.JavaCompile.Code;
import com.google.devtools.build.lib.util.DeterministicWriter;
import com.google.devtools.build.lib.util.Fingerprint;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.view.proto.Deps;
import com.google.protobuf.ExtensionRegistry;
import java.io.IOException;
import java.io.InputStream;
import java.util.HashMap;
import java.util.UUID;
import javax.annotation.Nullable;

/**
 * Action that rewrites a raw {@code .jdeps} proto produced by a path-mapped or root-relative Java
 * compilation action so that all dependency paths are restored to their full unmapped execution
 * paths.
 *
 * <p>Writing the unmapped {@code .jdeps} as the output of a separate action avoids mutating the
 * upstream spawn's {@code .jdeps} output in-place after execution, which is incompatible with
 * immutable remote output services (such as Buildbarn's {@code bb_clientd}) and breaks async remote
 * cache uploads.
 */
@Immutable
public final class UnmapJdepsAction extends AbstractFileWriteAction {
  private static final UUID GUID = UUID.fromString("4b7f4b4a-5e26-4d55-b92a-229c2be6e91c");
  public static final String MNEMONIC = "JavaUnmapJdeps";

  private final NestedSet<Artifact> actionInputs;
  private final NestedSet<Artifact> additionalArtifactsForPathMapping;
  private final boolean stripPaths;
  private final boolean insertDependencies;

  public UnmapJdepsAction(
      ActionOwner owner,
      Artifact rawJdeps,
      Artifact outputJdeps,
      NestedSet<Artifact> actionInputs,
      NestedSet<Artifact> additionalArtifactsForPathMapping,
      boolean stripPaths,
      boolean insertDependencies) {
    super(owner, NestedSetBuilder.create(Order.STABLE_ORDER, rawJdeps), outputJdeps);
    this.actionInputs = actionInputs;
    this.additionalArtifactsForPathMapping = additionalArtifactsForPathMapping;
    this.stripPaths = stripPaths;
    this.insertDependencies = insertDependencies;
  }

  static Artifact createRawJdepsArtifact(RuleContext ruleContext, Artifact outputDepsProto) {
    return ruleContext.getDerivedArtifact(
        outputDepsProto
            .getOutputDirRelativePath()
            .replaceName(outputDepsProto.getFilename() + ".raw"),
        outputDepsProto.getRoot());
  }

  @Override
  public String getMnemonic() {
    return MNEMONIC;
  }

  @Override
  protected String getRawProgressMessage() {
    return "Unmapping jdeps " + getPrimaryOutput().prettyPrint();
  }

  @Override
  public boolean isRemotable() {
    // .jdeps files are small and consumed in-process by downstream JavaCompileActions for reduced
    // classpath computation, so writing locally avoids unnecessary remote CAS round-trips.
    return false;
  }

  @Override
  protected void computeKey(
      ActionKeyContext actionKeyContext,
      @Nullable InputMetadataProvider inputMetadataProvider,
      Fingerprint fp)
      throws CommandLineExpansionException, InterruptedException {
    fp.addUUID(GUID);
    fp.addBoolean(stripPaths);
    fp.addPath(getPrimaryOutput().getExecPath());
    actionKeyContext.addNestedSetToFingerprint(fp, actionInputs);
    actionKeyContext.addNestedSetToFingerprint(fp, additionalArtifactsForPathMapping);
  }

  @Override
  public String describeKey() {
    StringBuilder message = new StringBuilder();
    message.append(getProgressMessage()).append('\n');
    message.append("  GUID: ").append(GUID).append('\n');
    message.append("  Strip paths: ").append(stripPaths).append('\n');
    message.append("  Output jdeps: ").append(getPrimaryOutput().getExecPathString()).append('\n');
    message.append("  Action inputs: ").append(actionInputs.toList().size()).append('\n');
    message
        .append("  Additional path-mapping artifacts: ")
        .append(additionalArtifactsForPathMapping.toList().size())
        .append('\n');
    return message.toString();
  }

  @Override
  public DeterministicWriter newDeterministicWriter(ActionExecutionContext ctx)
      throws InterruptedException, ExecException {
    Artifact rawJdeps = getPrimaryInput();
    JavaCompileActionContext javaContext = ctx.getContext(JavaCompileActionContext.class);
    Deps.Dependencies executorJdeps =
        javaContext != null ? javaContext.consumeDependencies(rawJdeps) : null;
    if (executorJdeps == null) {
      try (InputStream inputStream = ctx.getInputPath(rawJdeps).getInputStream()) {
        executorJdeps =
            Deps.Dependencies.parseFrom(inputStream, ExtensionRegistry.getEmptyRegistry());
      } catch (IOException e) {
        if (Thread.interrupted()) {
          throw new InterruptedException();
        }
        throw new EnvironmentalExecException(
            e,
            FailureDetail.newBuilder()
                .setMessage(".jdeps read IOException")
                .setJavaCompile(JavaCompile.newBuilder().setCode(Code.JDEPS_READ_IO_EXCEPTION))
                .build());
      }
    }

    Deps.Dependencies fullOutputDeps =
        unmapJdeps(executorJdeps, actionInputs, additionalArtifactsForPathMapping, stripPaths);

    if (insertDependencies && javaContext != null) {
      javaContext.insertDependencies(getPrimaryOutput(), fullOutputDeps);
    }

    return fullOutputDeps::writeTo;
  }

  /**
   * Rewrites a {@code .jdeps} proto to restore root-relative and/or config-stripped paths back to
   * their full unmapped execution paths.
   */
  @VisibleForTesting
  static Deps.Dependencies unmapJdeps(
      Deps.Dependencies executorJdeps,
      NestedSet<Artifact> actionInputs,
      NestedSet<Artifact> additionalArtifactsForPathMapping,
      boolean stripPaths) {
    if (executorJdeps.getDependencyCount() == 0) {
      return executorJdeps;
    }

    HashMap<String, PathFragment> mappedToOriginalPath = new HashMap<>();
    HashMap<PathFragment, PathFragment> rootRelativeToOriginalPath = new HashMap<>();
    for (Artifact actionInput :
        Iterables.concat(actionInputs.toList(), additionalArtifactsForPathMapping.toList())) {
      if (actionInput.isSourceArtifact()) {
        continue;
      }
      rootRelativeToOriginalPath.put(actionInput.getRootRelativePath(), actionInput.getExecPath());
      if (!stripPaths) {
        continue;
      }
      String mappedPath = StrippingPathMapper.strip(actionInput.getExecPath()).getPathString();
      PathFragment previousPath = mappedToOriginalPath.put(mappedPath, actionInput.getExecPath());
      if (previousPath != null && !previousPath.equals(actionInput.getExecPath())) {
        // Multiple inputs from different configs map to the same path. This is allowed when they
        // have identical content (checked by StrippingPathMapper.isPathStrippable). Pick any
        // original path for jdeps rewriting.
        mappedToOriginalPath.put(mappedPath, previousPath);
      }
    }

    boolean modified = false;
    Deps.Dependencies.Builder fullDepsBuilder = Deps.Dependencies.newBuilder(executorJdeps);
    for (Deps.Dependency.Builder dep : fullDepsBuilder.getDependencyBuilderList()) {
      PathFragment pathOnExecutor = PathFragment.create(dep.getPath());
      PathFragment originalPath = rootRelativeToOriginalPath.get(pathOnExecutor);
      if (originalPath == null && stripPaths) {
        originalPath = mappedToOriginalPath.get(pathOnExecutor.getPathString());
      }
      if (originalPath != null && !originalPath.equals(pathOnExecutor)) {
        dep.setPath(originalPath.getPathString());
        modified = true;
      }
    }
    return modified ? fullDepsBuilder.build() : executorJdeps;
  }
}
