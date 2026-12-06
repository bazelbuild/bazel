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
package com.google.devtools.build.lib.sandbox;

import com.google.devtools.build.lib.actions.ActionInput;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.Artifact.TreeFileArtifact;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.FileStateType;
import com.google.devtools.build.lib.actions.InputMetadataProvider;
import com.google.devtools.build.lib.actions.RunfilesArtifactValue;
import com.google.devtools.build.lib.actions.Spawn;
import com.google.devtools.build.lib.actions.VirtualActionInput;
import com.google.devtools.build.lib.sandbox.DarwinCloneWorkerTools.WarmToolProof;
import com.google.devtools.build.lib.sandbox.SandboxHelpers.SandboxInputs;
import com.google.devtools.build.lib.unix.UnixFileSystem;
import com.google.devtools.build.lib.util.OS;
import com.google.devtools.build.lib.vfs.DigestHashFunction;
import com.google.devtools.build.lib.vfs.Path;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot;
import com.google.devtools.build.lib.worker.WorkerKey.ToolBootstrapSnapshot.Kind;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.attribute.FileTime;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.SortedMap;
import java.util.TreeMap;
import java.util.concurrent.TimeUnit;

/**
 * Default-off equivalence check for tools ALREADY cold-cloned into a private, Seatbelt-sealed tree.
 * This is not permission to stage bytes, start a worker, or reuse an unsealed worker. The caller
 * must bind {@code sealedSnapshot} to that existing worker and keep its tool tree inaccessible to
 * writes by the worker and its descendants. Unrelated same-UID host writers are out of scope.
 *
 * <p>The cold proof binds the complete metadata selection to a verified snapshot; for an existing
 * sealed worker, the snapshot's private file/link topology does not need to be rebuilt from the
 * host. The current selection key, exact mapping, and link texts must still match. File modes
 * require a nofollow stat; neither file contents nor directories are enumerated here. This is not
 * a substitute for the first full SHA verification when staging tools for a live worker.
 */
public final class DarwinSealedWorkerToolCandidate {
  private DarwinSealedWorkerToolCandidate() {}

  public static boolean matches(
      boolean enabled,
      Spawn spawn,
      SortedMap<PathFragment, ActionInput> inputMapping,
      SandboxInputs allInputs,
      InputMetadataProvider metadata,
      Path hostExecRoot,
      WarmToolProof proof,
      ToolBootstrapSnapshot sealedSnapshot) {
    if (!enabled
        || spawn == null
        || inputMapping == null
        || allInputs == null
        || metadata == null
        || hostExecRoot == null
        || proof == null
        || sealedSnapshot == null
        || OS.getCurrent() != OS.DARWIN
        || !(hostExecRoot.getFileSystem() instanceof UnixFileSystem)
        || hostExecRoot.getFileSystem().getDigestFunction() != DigestHashFunction.SHA256
        || inputMapping.size() > 131072
        || !proof.matchesExecRoot(hostExecRoot)
        || !proof.snapshot().sameManifest(sealedSnapshot)) {
      return false;
    }
    try {
      SortedMap<PathFragment, ActionInput> mapping = new TreeMap<>(inputMapping.comparator());
      mapping.putAll(inputMapping);
      SortedMap<PathFragment, Path> mapped =
          DarwinDeclaredToolInputs.mappedPaths(spawn, mapping, metadata, hostExecRoot);
      if (!mapped.keySet().equals(sealedSnapshot.tools().keySet())) {
        return false;
      }
      Optional<DarwinDeclaredToolInputs.PartialSelection> selection =
          DarwinDeclaredToolInputs.partialSelection(spawn, mapping, metadata, hostExecRoot);
      if (selection.isEmpty() || !selection.get().contentKey().equals(proof.selectionKey())) {
        return false;
      }
      Set<PathFragment> eligible = new HashSet<>();
      Set<PathFragment> excluded = new HashSet<>();
      Set<PathFragment> relativeLinks = new HashSet<>();
      Set<PathFragment> fileNames = new HashSet<>();
      for (var entry : sealedSnapshot.tools().entrySet()) {
        if (entry.getValue().kind() == Kind.DIR_LINK) {
          excluded.add(entry.getKey());
        } else if (entry.getValue().kind() == Kind.FILE
            || entry.getValue().kind() == Kind.LINK
            || entry.getValue().kind() == Kind.EMPTY) {
          eligible.add(entry.getKey());
          if (entry.getValue().kind() == Kind.FILE) {
            fileNames.add(entry.getKey());
          } else if (entry.getValue().kind() == Kind.LINK) {
            relativeLinks.add(entry.getKey());
          }
        } else {
          return false;
        }
      }
      if (!selection.get().eligibleMappedPaths().equals(eligible)
          || !selection.get().excludedMappedPaths().equals(excluded)
          || !selection.get().symlinkTargets().keySet().equals(relativeLinks)
          || !sealedSnapshot.fileModes().keySet().equals(fileNames)) {
        return false;
      }
      Map<PathFragment, Path> treeRoots = new HashMap<>();
      for (var entry : mapped.entrySet()) {
        if (mapping.get(entry.getKey()) instanceof TreeFileArtifact child) {
          PathFragment root = entry.getKey();
          for (int i = 0; i < child.getParentRelativePath().segmentCount(); i++) {
            root = root.getParentDirectory();
          }
          Path physical = hostExecRoot.getRelative(child.getParent().getExecPath());
          Path previous = treeRoots.putIfAbsent(root, physical);
          if (previous != null && !previous.equals(physical)) {
            return false;
          }
        }
      }
      Map<PathFragment, Map<ActionInput, FileArtifactValue>> runfiles = runfiles(spawn, metadata);
      for (var entry : mapped.entrySet()) {
        PathFragment name = entry.getKey();
        ActionInput input = mapping.get(name);
        Path source = entry.getValue();
        var tool = sealedSnapshot.tools().get(name);
        if (tool.kind() == Kind.EMPTY) {
          if (input != VirtualActionInput.EMPTY_MARKER
              || source != null
              || !allInputs.getFiles().containsKey(name)
              || allInputs.getFiles().get(name) != null
              || allInputs.getSymlinks().containsKey(name)
              || tool.source() != null
              || tool.link() != null
              || !MessageDigest.isEqual(
                  MessageDigest.getInstance("SHA-256").digest(), tool.digest().toByteArray())) {
            return false;
          }
          continue;
        }
        if (input == null
            || input instanceof VirtualActionInput
            || input.isDirectory()
            || input.getExecPath().isEmpty()
            || input.getExecPath().isAbsolute()
            || input.getExecPath().containsUplevelReferences()
            || source == null
            || !source.equals(hostExecRoot.getRelative(input.getExecPath()))
            || !input.getExecPath().equals(tool.source())) {
          return false;
        }
        if (tool.kind() == Kind.LINK || tool.kind() == Kind.DIR_LINK) {
          PathFragment declared = allInputs.getSymlinks().get(name);
          if (declared == null || allInputs.getFiles().containsKey(name)
              || !Files.isSymbolicLink(source.getPathFile().toPath())) {
            return false;
          }
          String raw = Files.readSymbolicLink(source.getPathFile().toPath()).toString();
          PathFragment text = DarwinDeclaredToolInputs.canonicalPrivateLinkText(raw).orElse(null);
          if (text == null || text.isEmpty() || !declared.equals(text)) {
            return false;
          }
          if (tool.kind() == Kind.LINK) {
            if (text.isAbsolute() || !text.equals(tool.link())
                || !text.equals(selection.get().symlinkTargets().get(name))) {
              return false;
            }
          } else {
            PathFragment canonical = name.getParentDirectory().getRelative(tool.link());
            Path expected = treeRoots.get(canonical);
            if (expected == null || !source.resolveSymbolicLinks().equals(expected)
                || !MessageDigest.isEqual(
                    MessageDigest.getInstance("SHA-256")
                        .digest(raw.getBytes(StandardCharsets.UTF_8)), tool.digest().toByteArray())) {
              return false;
            }
          }
          continue;
        }
        if (input.isSymlink() || allInputs.getSymlinks().containsKey(name)
            || !allInputs.getFiles().containsKey(name)
            || !source.equals(allInputs.getFiles().get(name))) {
          return false;
        }
        FileArtifactValue value = null;
        boolean inRunfiles = false;
        for (var root : runfiles.entrySet()) {
          if (name.startsWith(root.getKey())) {
            value = root.getValue().get(input);
            inRunfiles = true;
            break;
          }
        }
        if (!inRunfiles) {
          value = metadata.getInputMetadata(input);
        }
        if (value == null
            || value.getType() != FileStateType.REGULAR_FILE
            || value instanceof FileArtifactValue.ConstantMetadataValue
            || value.isRemote() || value.isInMemoryOutput() || value.getResolvedPath() != null
            || value.getDigest() == null || value.getDigest().length != 32
            || !Arrays.equals(value.getDigest(), tool.digest().toByteArray())
            || (input instanceof Artifact artifact && artifact.isConstantMetadata())) {
          return false;
        }
        // The cold source stamp detects stale metadata and same-size source replacements.
        Map<String, Object> attributes =
            Files.readAttributes(
                source.getPathFile().toPath(),
                "unix:dev,ino,mode,size,lastModifiedTime,ctime,nlink",
                LinkOption.NOFOLLOW_LINKS);
        long mode = ((Number) attributes.get("mode")).longValue();
        long size = ((Number) attributes.get("size")).longValue();
        long nlink = ((Number) attributes.get("nlink")).longValue();
        if (mode != sealedSnapshot.fileModes().get(name)
            || size != value.getSize()
            || nlink != 1
            || !proof.matchesSourceStamp(
                name,
                ((Number) attributes.get("dev")).longValue(),
                ((Number) attributes.get("ino")).longValue(),
                mode,
                size,
                ((FileTime) attributes.get("lastModifiedTime")).to(TimeUnit.NANOSECONDS),
                ((FileTime) attributes.get("ctime")).to(TimeUnit.NANOSECONDS),
                nlink)) {
          return false;
        }
      }
      return true;
    } catch (IOException | NoSuchAlgorithmException | RuntimeException e) {
      return false;
    }
  }

  private static Map<PathFragment, Map<ActionInput, FileArtifactValue>> runfiles(
      Spawn spawn, InputMetadataProvider metadata) {
    Map<PathFragment, Map<ActionInput, FileArtifactValue>> roots = new HashMap<>();
    for (ActionInput tool : spawn.getToolFiles().toSet()) {
      if (!(tool instanceof Artifact artifact) || !artifact.isRunfilesTree()) {
        continue;
      }
      RunfilesArtifactValue value = metadata.getRunfilesMetadata(tool);
      if (value == null) {
        continue;
      }
      PathFragment root = value.getRunfilesTree().getExecPath();
      if (!spawn.getPathMapper().isNoop() && root.getBaseName().endsWith(".runfiles")) {
        String name = root.getBaseName();
        root = spawn.getPathMapper().map(root.replaceName(name.substring(0, name.length() - 9)))
            .replaceName(name);
      }
      Map<ActionInput, FileArtifactValue> members = new HashMap<>();
      value.forEachFile(members::put);
      value.forEachTree(
          (tree, treeValue) -> {
            if (treeValue != null) {
              members.putAll(treeValue.getChildValues());
            }
          });
      roots.put(root, members);
    }
    return roots;
  }
}
