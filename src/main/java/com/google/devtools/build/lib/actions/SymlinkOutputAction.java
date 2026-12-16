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
package com.google.devtools.build.lib.actions;

import com.google.devtools.build.lib.actions.Artifact.SourceArtifact;
import java.io.IOException;
import javax.annotation.Nullable;

/**
 * An action whose output is a symlink aliasing {@link #getPrimaryInput}, allowing {@link
 * ActionCacheChecker} to reconstruct missing output file metadata from input metadata when outputs
 * are kept only in memory.
 */
public interface SymlinkOutputAction extends Action {

  /**
   * Reconstructs the metadata of a single-file symlink output from its primary input metadata,
   * preserving the resolved path for source artifact targets.
   *
   * <p>Returns {@code null} if {@code output} is not the primary output, the primary input is
   * absent or a directory, input metadata is missing or nonexistent, or an implementation opts out,
   * leaving callers without reconstructed metadata for {@code output}.
   */
  @Nullable
  default FileArtifactValue reconstructOutputFileMetadata(
      Artifact output, InputMetadataProvider inputMetadataProvider) throws IOException {
    if (!output.equals(getPrimaryOutput())) {
      return null;
    }
    Artifact primaryInput = getPrimaryInput();
    if (primaryInput == null || primaryInput.isDirectory()) {
      return null;
    }
    FileArtifactValue metadata = inputMetadataProvider.getInputMetadata(primaryInput);
    if (metadata == null || !metadata.getType().exists()) {
      return null;
    }
    return primaryInput instanceof SourceArtifact
        ? FileArtifactValue.createFromExistingWithResolvedPath(
            metadata, primaryInput.getPath().asFragment())
        : metadata;
  }
}
