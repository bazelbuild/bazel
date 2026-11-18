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

import static java.nio.charset.StandardCharsets.ISO_8859_1;

import com.google.common.base.Splitter;
import com.google.common.base.Throwables;
import com.google.devtools.build.lib.actions.ExecException;
import com.google.devtools.build.lib.actions.RunfilesTree;
import com.google.devtools.build.lib.analysis.RunfilesSupport;
import com.google.devtools.build.lib.analysis.SourceManifestAction;
import com.google.devtools.build.lib.analysis.config.BuildConfigurationValue.RunfileSymlinksMode;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestUtils;
import com.google.devtools.build.lib.vfs.FileStatus;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.vfs.Symlinks;
import com.google.devtools.build.lib.vfs.XattrProvider;
import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.util.Arrays;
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

  /** Creates or updates input runfiles trees for a spawn. */
  public void updateRunfiles(Iterable<RunfilesTree> runfilesTrees)
      throws ExecException, IOException, InterruptedException {
    for (RunfilesTree tree : runfilesTrees) {
      PathFragment runfilesDir = tree.getExecPath();
      if (tree.isBuildRunfileLinks()) {
        continue;
      }

      var freshFuture = new CompletableFuture<Void>();
      CompletableFuture<Void> priorFuture = updatedTrees.putIfAbsent(runfilesDir, freshFuture);

      if (priorFuture == null) {
        // We are the first attempt; update the runfiles tree and mark the future complete.
        try {
          updateRunfilesTree(tree);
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
  }

  private void updateRunfilesTree(RunfilesTree tree) throws IOException, ExecException {
    Path runfilesDir = execRoot.getRelative(tree.getExecPath());
    PathFragment inputManifestExecPath = RunfilesSupport.inputManifestExecPath(tree.getExecPath());
    Path inputManifest = execRoot.getRelative(inputManifestExecPath);
    // Without an action that writes the input manifest, its path next to the runfiles directory is
    // not reserved, so the manifest is generated here and only written into the runfiles directory.
    byte[] generatedManifest = tree.isBuildRunfileManifests() ? null : generateManifest(tree);
    FileStatus inputManifestStat = null;
    if (generatedManifest == null) {
      inputManifestStat = inputManifest.statIfFound();
      if (inputManifestStat == null) {
        return;
      }
    }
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
            && Arrays.equals(
                DigestUtils.getDigestWithManualFallback(
                    outputManifestExecPath, outputManifest, xattrProvider, outputManifestStat),
                generatedManifest != null
                    ? outputManifest
                        .getFileSystem()
                        .getDigestFunction()
                        .getHashFunction()
                        .hashBytes(generatedManifest)
                        .asBytes()
                    // The input manifest is an action output, so looking it up by its exec path
                    // hits the entry made when it was produced.
                    : DigestUtils.getDigestWithManualFallback(
                        inputManifestExecPath, inputManifest, xattrProvider, inputManifestStat))
            && (OS.getCurrent() != OS.WINDOWS
                || isRunfilesDirectoryPopulated(runfilesDir, outputManifest))) {
          return;
        }
      }
    } catch (IOException e) {
      // Ignore it - we will just try to create runfiles directory.
    }

    if (!runfilesDir.exists()) {
      runfilesDir.createDirectoryAndParents();
    }

    SymlinkTreeHelper helper = new SymlinkTreeHelper(inputManifest, outputManifest, runfilesDir);

    switch (tree.getSymlinksMode()) {
      case CREATE -> {
        helper.createRunfilesSymlinks(tree.getMapping());
        if (generatedManifest != null) {
          helper.writeManifest(generatedManifest);
        } else {
          helper.linkManifest();
        }
      }
      case SKIP -> {
        if (generatedManifest != null) {
          helper.createMinimalRunfilesDirectory(generatedManifest);
        } else {
          helper.createMinimalRunfilesDirectory();
        }
      }
    }
  }

  /** Returns the manifest a source manifest action would have written for {@code tree}. */
  private static byte[] generateManifest(RunfilesTree tree) throws IOException {
    ByteArrayOutputStream manifest = new ByteArrayOutputStream();
    SourceManifestAction.writeSourceSymlinksManifest(manifest, tree.getMapping());
    return manifest.toByteArray();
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
