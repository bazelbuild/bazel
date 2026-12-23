// Copyright 2019 The Bazel Authors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
package com.google.devtools.build.lib.exec;

import static com.google.common.base.Preconditions.checkNotNull;
import static java.nio.charset.StandardCharsets.ISO_8859_1;

import com.google.common.base.Splitter;
import com.google.common.base.Throwables;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.ExecException;
import com.google.devtools.build.lib.actions.RunfilesTree;
import com.google.devtools.build.lib.actions.UserExecException;
import com.google.devtools.build.lib.analysis.RunfilesSupport;
import com.google.devtools.build.lib.analysis.config.BuildConfigurationValue.RunfileSymlinksMode;
import com.google.devtools.build.lib.cmdline.LabelConstants;
import com.google.devtools.build.lib.exec.SpawnRunner.SpawnExecutionContext;
import com.google.devtools.build.lib.server.FailureDetails.FailureDetail;
import com.google.devtools.build.lib.server.FailureDetails.Spawn;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestUtils;
import com.google.devtools.build.lib.vfs.FileSystemUtils;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.vfs.XattrProvider;
import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.ConcurrentHashMap;
import javax.annotation.concurrent.ThreadSafe;

/**
 * Utility used in local execution to create a runfiles tree if {@code --nobuild_runfile_links} has
 * been specified.
 *
 * <p>It is safe to call {@link #updateRunfiles} concurrently.
 */
@ThreadSafe
public class RunfilesTreeUpdater {
  private final Path execRoot;
  private final XattrProvider xattrProvider;

  /**
   * Deduplicates multiple attempts to update the same runfiles tree.
   *
   * <p>Attempts may occur concurrently, e.g. if multiple local actions have the same input.
   *
   * <p>The presence of an entry in the map signifies that an earlier attempt to update the
   * corresponding runfiles tree was started, and will (have) set the future upon completion.
   */
  private final ConcurrentHashMap<PathFragment, CompletableFuture<Void>> updatedTrees =
      new ConcurrentHashMap<>();

  public RunfilesTreeUpdater(Path execRoot, XattrProvider xattrProvider) {
    this.execRoot = execRoot;
    this.xattrProvider = xattrProvider;
  }

  /** Stages the trees in the execroot for an unsandboxed spawn. */
  public void updateRunfilesForSpawn(List<Artifact> trees, SpawnExecutionContext context)
      throws ExecException, IOException, InterruptedException {
    if (trees.isEmpty()) {
      return;
    }
    // Expanding a tree for spawn input prefetch yields its files but omits its manifest.
    var provider = context.getInputMetadataProvider();
    var remoteManifests = new ArrayList<Artifact>();
    for (Artifact artifact : trees) {
      RunfilesTree tree = provider.getRunfilesMetadata(artifact).getRunfilesTree();
      if (tree.isBuildRunfileLinks()) {
        continue;
      }
      Artifact manifest = tree.getRunfilesManifest();
      if (manifest == null) {
        throw new UserExecException(
            FailureDetail.newBuilder()
                .setMessage(
                    "Unsandboxed execution requires --build_runfile_manifests to stage "
                        + tree.getExecPath())
                .setSpawn(Spawn.newBuilder().setCode(Spawn.Code.EXECUTION_DENIED))
                .build());
      }
      if (updatedTrees.containsKey(tree.getExecPath())) {
        continue;
      }
      var metadata = provider.getInputMetadata(manifest);
      if (checkNotNull(metadata, "Missing metadata for runfiles manifest %s", manifest)
          .isRemote()) {
        remoteManifests.add(manifest);
      }
    }
    // A lost input can be retried. Do not memoize a failed download in updatedTrees.
    if (!remoteManifests.isEmpty()) {
      context.prefetchInputsAndWait(remoteManifests);
    }

    for (Artifact artifact : trees) {
      RunfilesTree tree = provider.getRunfilesMetadata(artifact).getRunfilesTree();
      updateRunfiles(artifact, tree);
    }
  }

  /** Stages the given runfiles tree if its links were not built eagerly. */
  public void updateRunfiles(Artifact artifact, RunfilesTree tree)
      throws ExecException, IOException, InterruptedException {
    PathFragment runfilesDir = tree.getExecPath();
    Artifact manifest = tree.getRunfilesManifest();
    if (tree.isBuildRunfileLinks() || manifest == null) {
      return;
    }

    var freshFuture = new CompletableFuture<Void>();
    CompletableFuture<Void> priorFuture = updatedTrees.putIfAbsent(runfilesDir, freshFuture);

    if (priorFuture == null) {
      // We are the first attempt; update the runfiles tree and mark the future complete.
      try {
        updateRunfilesTree(artifact, tree, manifest);
        freshFuture.complete(null);
      } catch (Exception e) {
        freshFuture.completeExceptionally(e);
        throw e;
      }
    } else {
      // There was a previous attempt; wait for it to complete.
      try {
        priorFuture.join();
      } catch (CompletionException e) {
        Throwable cause = e.getCause();
        if (cause != null) {
          Throwables.throwIfInstanceOf(cause, ExecException.class);
          Throwables.throwIfInstanceOf(cause, IOException.class);
          Throwables.throwIfInstanceOf(cause, InterruptedException.class);
          Throwables.throwIfUnchecked(cause);
        }
        throw new AssertionError("Unexpected exception", e);
      }
    }
  }

  /**
   * Ensures that {@code bazel run} can chdir into the tree, including when links were built
   * eagerly.
   */
  public void ensureWorkspaceDirectory(Artifact tree) throws IOException {
    ensureDirectories(tree, tree.getPath().getRelative(LabelConstants.MAIN_REPO_DIR_NAME));
  }

  /** Every cache hit can reach the updater without action execution checking these directories. */
  private static void ensureDirectories(Artifact tree, Path directory) throws IOException {
    Path root = tree.getRoot().getRoot().asPath();
    if (!directory.startsWith(root)) {
      // An overridden runfiles path may share only part of the trusted artifact root.
      root = FileSystemUtils.commonAncestor(root, directory);
      if (root == null) {
        throw new IOException("No common ancestor for " + tree.getPath() + " and " + directory);
      }
    }
    Path path = root;
    for (String name : directory.relativeTo(root).segments()) {
      path = path.getChild(name);
      var stat = path.statIfFound(Symlinks.NOFOLLOW);
      if (stat == null) {
        path.getParentDirectory().createDirectoryAndParents();
        path.createDirectory(); // Unlike createDirectoryAndParents, does not follow symlinks.
      } else if (!stat.isDirectory()) {
        throw new IOException("Cannot stage " + tree.getExecPath() + ": not a directory: " + path);
      }
    }
  }

  private void updateRunfilesTree(Artifact artifact, RunfilesTree tree, Artifact manifest)
      throws IOException, ExecException {
    Path runfilesDir = execRoot.getRelative(tree.getExecPath());
    PathFragment inputManifestExecPath = manifest.getExecPath();
    Path inputManifest = execRoot.getRelative(inputManifestExecPath);
    var inputManifestStat = inputManifest.stat();
    ensureDirectories(artifact, runfilesDir.getParentDirectory());
    PathFragment outputManifestExecPath =
        RunfilesSupport.outputManifestExecPath(tree.getExecPath());
    Path outputManifest = execRoot.getRelative(outputManifestExecPath);
    try {
      // Avoid rebuilding the runfiles directory if the manifest in it matches the input manifest,
      // implying the symlinks exist and are already up to date. If the output manifest is a
      // symbolic link, it is likely a symbolic link to the input manifest, so we cannot trust it as
      // an up-to-date check.
      // On Windows, where symlinks may be silently replaced by copies, a previous run in SKIP mode
      // could have resulted in an output manifest that is an identical copy of the input manifest,
      // which we must not treat as up to date, but we also don't want to unnecessarily rebuild the
      // runfiles directory all the time. Instead, check for the presence of the first runfile in
      // the manifest. If it is present, we can be certain that the previous mode wasn't SKIP.
      if (tree.getSymlinksMode() == RunfileSymlinksMode.CREATE) {
        // Not following symlinks means that the stat describes the output manifest itself, which is
        // only the file we digest below if it isn't a symbolic link - which is checked first.
        var outputManifestStat = outputManifest.statIfFound(Symlinks.NOFOLLOW);
        if (outputManifestStat != null
            && !outputManifestStat.isSymbolicLink()
            && runfilesDir.isDirectory(Symlinks.NOFOLLOW)
            && Arrays.equals(
                DigestUtils.getDigestWithManualFallback(
                    outputManifestExecPath, outputManifest, xattrProvider, outputManifestStat),
                // The input manifest is an action output, so looking it up by its exec path hits
                // the entry made when it was produced.
                DigestUtils.getDigestWithManualFallback(
                    inputManifestExecPath, inputManifest, xattrProvider, inputManifestStat))
            && (OS.getCurrent() != OS.WINDOWS
                || isRunfilesDirectoryPopulated(runfilesDir, outputManifest))) {
          return;
        }
      }
    } catch (IOException e) {
      // Ignore it - we will just try to create runfiles directory.
    }

    SymlinkTreeHelper helper = new SymlinkTreeHelper(inputManifest, outputManifest, runfilesDir);

    switch (tree.getSymlinksMode()) {
      case CREATE -> {
        helper.createRunfilesSymlinks(tree.getMapping());
        helper.linkManifest();
      }
      case SKIP -> helper.createMinimalRunfilesDirectory();
    }
  }

  private static boolean isRunfilesDirectoryPopulated(Path runfilesDir, Path outputManifest) {
    String relativeRunfilePath;
    try (BufferedReader reader =
        new BufferedReader(new InputStreamReader(outputManifest.getInputStream(), ISO_8859_1))) {
      // If it is created at all, the manifest always contains at least one line.
      relativeRunfilePath = Splitter.on(' ').splitToList(reader.readLine()).get(0);
      // The runfile could be a dangling symlink.
      return runfilesDir.getRelative(relativeRunfilePath).exists(Symlinks.NOFOLLOW);
    } catch (IOException e) {
      // Instead of failing outright, just assume the runfiles directory is not populated.
      return false;
    }
  }
}
