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

package com.google.devtools.build.lib.actions.cache;

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.base.Preconditions.checkState;
import static com.google.common.collect.ImmutableMap.toImmutableMap;
import static java.util.Objects.requireNonNull;

import com.google.common.base.MoreObjects;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableMap;
import com.google.common.io.BaseEncoding;
import com.google.devtools.build.lib.actions.Artifact;
import com.google.devtools.build.lib.actions.Artifact.TreeArtifact;
import com.google.devtools.build.lib.actions.FileArtifactValue;
import com.google.devtools.build.lib.actions.FileArtifactValue.ConstantMetadataValue;
import com.google.devtools.build.lib.actions.FileArtifactValue.ProxyFileArtifactValue;
import com.google.devtools.build.lib.actions.MetadataDigestUtils;
import com.google.devtools.build.lib.actions.cache.Protos.ActionCacheStatistics;
import com.google.devtools.build.lib.actions.cache.Protos.ActionCacheStatistics.MissReason;
import com.google.devtools.build.lib.concurrent.ThreadSafety.ThreadCompatible;
import com.google.devtools.build.lib.skyframe.TreeArtifactValue;
import com.google.devtools.build.lib.skyframe.TreeArtifactValue.ArchivedRepresentation;
import com.google.devtools.build.lib.util.Fingerprint;
import com.google.devtools.build.lib.vfs.DigestUtils;
import com.google.devtools.build.lib.vfs.OutputPermissions;
import com.google.devtools.build.lib.vfs.PathFragment;
import com.google.errorprone.annotations.CanIgnoreReturnValue;
import java.io.IOException;
import java.io.PrintStream;
import java.time.Duration;
import java.util.HashMap;
import java.util.Map;
import java.util.Optional;
import java.util.function.Predicate;
import javax.annotation.Nullable;

/**
 * An interface defining a cache of already-executed Actions.
 *
 * <p>The name of this class is misleading; it doesn't cache the actual actions, only a fingerprint
 * of all action properties that matter for cache invalidation (action key, path and contents of
 * input and outputs files, environment variables, execution properties, and certain flags), so we
 * can tell if we need to rerun an action given the current state of the file system.
 *
 * <p>Each action entry uses the path of the action's primary output as the key.
 */
@ThreadCompatible
public interface ActionCache {

  /** Updates the cache entry for the specified key. */
  void put(PathFragment key, ActionCache.Entry entry);

  /**
   * Returns the cache entry for the specified key, or null if not found.
   *
   * <p>If an entry exists but is corrupted, returns {@link ActionCache.Entry#CORRUPTED}. Callers
   * should check {@link ActionCache.Entry#isCorrupted()} before inspecting anything else on the
   * entry.
   */
  @Nullable
  ActionCache.Entry get(PathFragment key);

  /** Removes entry from cache */
  void remove(PathFragment key);

  /** Removes entry from cache that matches the predicate. */
  void removeIf(Predicate<ActionCache.Entry> predicate);

  /**
   * Returns a path fragment equal to {@code execPath} that this cache retains anyway, or {@code
   * execPath} itself if there is none.
   *
   * <p>Artifacts created after the cache has been loaded from disk use this to share their exec
   * paths with it.
   */
  default PathFragment canonicalizeExecPath(PathFragment execPath) {
    return execPath;
  }

  /** An action cache entry. */
  final class Entry {
    /** Unique instance standing for a corrupted cache entry. */
    public static final ActionCache.Entry CORRUPTED =
        new Entry(
            null, null, null, false, ImmutableMap.of(), ImmutableMap.of(), ImmutableList.of());

    private static final byte[] EMPTY_DIGEST = new byte[1];

    // Digest of all relevant properties of the action for cache invalidation purposes.
    // Null if the entry is corrupted.
    @Nullable private final byte[] digest;

    // List of direct (non-scheduling-dependency) input paths discovered by the action.
    // Null if the action does not discover inputs.
    @Nullable private final ImmutableList<PathFragment> directDiscoveredInputPaths;

    // List of discovered input paths that are beneath the action's scheduling dependencies.
    // Null if the action does not discover inputs.
    @Nullable private final ImmutableList<PathFragment> schedulingDepDiscoveredInputPaths;

    private final boolean prunedInputs;

    // Output metadata.
    // Only present when building without the bytes, and even then, only for remotely stored files.
    private final ImmutableMap<PathFragment, FileArtifactValue> outputFileMetadata;
    private final ImmutableMap<PathFragment, SerializableTreeArtifactValue> outputTreeMetadata;
    private final ImmutableList<PathFragment> proxyOutputs;

    Entry(
        @Nullable byte[] digest,
        @Nullable ImmutableList<PathFragment> directDiscoveredInputPaths,
        @Nullable ImmutableList<PathFragment> schedulingDepDiscoveredInputPaths,
        boolean prunedInputs,
        ImmutableMap<PathFragment, FileArtifactValue> outputFileMetadata,
        ImmutableMap<PathFragment, SerializableTreeArtifactValue> outputTreeMetadata,
        ImmutableList<PathFragment> proxyOutputs) {
      checkArgument(
          !prunedInputs || directDiscoveredInputPaths != null,
          "Action had unused inputs but no discovered inputs");
      checkArgument(
          (directDiscoveredInputPaths == null) == (schedulingDepDiscoveredInputPaths == null),
          "directDiscoveredInputPaths and schedulingDepDiscoveredInputPaths must both be null or"
              + " both non-null");
      this.digest = digest;
      this.directDiscoveredInputPaths = directDiscoveredInputPaths;
      this.schedulingDepDiscoveredInputPaths = schedulingDepDiscoveredInputPaths;
      this.prunedInputs = prunedInputs;
      this.outputFileMetadata = outputFileMetadata;
      this.outputTreeMetadata = outputTreeMetadata;
      this.proxyOutputs = proxyOutputs;
    }

    /** Returns whether this cache entry is corrupted and should be ignored. */
    public boolean isCorrupted() {
      return digest == null;
    }

    /**
     * Returns a digest encoding all relevant properties of the action for cache invalidation
     * purposes.
     */
    public byte[] getDigest() {
      checkState(!isCorrupted());
      return digest;
    }

    /** Returns whether the action discovers inputs. */
    public boolean discoversInputs() {
      checkState(!isCorrupted());
      return directDiscoveredInputPaths != null;
    }

    /**
     * Whether the action detected unused inputs.
     *
     * <p>If true, implies {@link #discoversInputs()}, and {@link #getDirectDiscoveredInputPaths()}
     * / {@link #getSchedulingDepDiscoveredInputPaths()} return the used inputs.
     */
    public boolean prunedInputs() {
      checkState(!isCorrupted());
      return prunedInputs;
    }

    /**
     * Returns the list of discovered input paths that are not tagged as scheduling dependencies, or
     * null if the action does not discover inputs.
     */
    @Nullable
    public ImmutableList<PathFragment> getDirectDiscoveredInputPaths() {
      checkState(!isCorrupted());
      return directDiscoveredInputPaths;
    }

    /**
     * Returns the list of discovered input paths tagged as beneath the action's scheduling
     * dependencies, or null if the action does not discover inputs.
     */
    @Nullable
    public ImmutableList<PathFragment> getSchedulingDepDiscoveredInputPaths() {
      checkState(!isCorrupted());
      return schedulingDepDiscoveredInputPaths;
    }

    /** Gets the metadata of an output file. */
    @Nullable
    public FileArtifactValue getOutputFile(Artifact output) {
      checkState(!isCorrupted());
      return outputFileMetadata.get(output.getExecPath());
    }

    /** Gets the metadata of all output files. */
    public ImmutableMap<PathFragment, FileArtifactValue> getOutputFiles() {
      checkState(!isCorrupted());
      return outputFileMetadata;
    }

    /** Gets the metadata of an output tree. */
    @Nullable
    public SerializableTreeArtifactValue getOutputTree(TreeArtifact output) {
      checkState(!isCorrupted());
      return outputTreeMetadata.get(output.getExecPath());
    }

    /** Gets the metadata of all output trees. */
    public ImmutableMap<PathFragment, SerializableTreeArtifactValue> getOutputTrees() {
      checkState(!isCorrupted());
      return outputTreeMetadata;
    }

    /** Returns a list of exec paths for {@linkplain ProxyFileArtifactValue proxied} outputs. */
    public ImmutableList<PathFragment> getProxyOutputs() {
      checkState(!isCorrupted());
      return proxyOutputs;
    }

    /** Returns whether this entry stores any output metadata. */
    public boolean hasOutputMetadata() {
      checkState(!isCorrupted());
      return !outputFileMetadata.isEmpty()
          || !outputTreeMetadata.isEmpty()
          || !proxyOutputs.isEmpty();
    }

    @Override
    public String toString() {
      return MoreObjects.toStringHelper(this)
          .add("digest", digest)
          .add("directDiscoveredInputPaths", directDiscoveredInputPaths)
          .add("schedulingDepDiscoveredInputPaths", schedulingDepDiscoveredInputPaths)
          .add("outputFileMetadata", outputFileMetadata)
          .add("outputTreeMetadata", outputTreeMetadata)
          .add("proxyOutputs", proxyOutputs)
          .toString();
    }

    void dump(PrintStream out) {
      if (isCorrupted()) {
        out.println("  CORRUPTED");
        return;
      }
      out.format("  digest = %s\n", formatDigest(digest));
      if (directDiscoveredInputPaths != null) {
        out.println("  directDiscoveredInputPaths =");
        for (PathFragment path : ImmutableList.sortedCopyOf(directDiscoveredInputPaths)) {
          out.format("    %s\n", path);
        }
      }
      if (schedulingDepDiscoveredInputPaths != null
          && !schedulingDepDiscoveredInputPaths.isEmpty()) {
        out.println("  schedulingDepDiscoveredInputPaths =");
        for (PathFragment path : ImmutableList.sortedCopyOf(schedulingDepDiscoveredInputPaths)) {
          out.format("    %s\n", path);
        }
      }

      if (!outputFileMetadata.isEmpty()) {
        out.println("  outputFileMetadata =");
        for (PathFragment path : ImmutableList.sortedCopyOf(outputFileMetadata.keySet())) {
          out.format("    %s = %s\n", path, outputFileMetadata.get(path));
        }
      }

      if (!outputTreeMetadata.isEmpty()) {
        out.println("  outputTreeMetadata =");
        for (PathFragment path : ImmutableList.sortedCopyOf(outputTreeMetadata.keySet())) {
          out.format("    %s = %s\n", path, outputTreeMetadata.get(path));
        }
      }
    }

    private static String formatDigest(byte[] digest) {
      return BaseEncoding.base16().lowerCase().encode(digest);
    }

    /** Serializable representation of {@link TreeArtifactValue}. */
    public record SerializableTreeArtifactValue(
        ImmutableMap<String, FileArtifactValue> childValues,
        Optional<FileArtifactValue> archivedFileValue,
        Optional<PathFragment> resolvedPath) {
      public SerializableTreeArtifactValue {
        requireNonNull(childValues, "childValues");
        requireNonNull(archivedFileValue, "archivedFileValue");
        requireNonNull(resolvedPath, "resolvedPath");
      }

      /**
       * Creates {@link SerializableTreeArtifactValue} from {@link TreeArtifactValue} by collecting
       * children and archived artifact which are remote.
       */
      public static SerializableTreeArtifactValue create(TreeArtifactValue treeMetadata) {
        ImmutableMap<String, FileArtifactValue> childValues =
            treeMetadata.getChildValues().entrySet().stream()
                // Only save remote tree file
                .filter(e -> e.getValue().isRemote())
                .collect(
                    toImmutableMap(
                        e -> e.getKey().getTreeRelativePathString(), Map.Entry::getValue));

        // Only save remote archived artifact
        Optional<FileArtifactValue> archivedFileValue =
            treeMetadata
                .getArchivedRepresentation()
                .filter(ar -> ar.archivedFileValue().isRemote())
                .map(ArchivedRepresentation::archivedFileValue);

        Optional<PathFragment> resolvedPath = treeMetadata.getResolvedPath();

        return new SerializableTreeArtifactValue(childValues, archivedFileValue, resolvedPath);
      }
    }

    /** A builder for an action cache entry. */
    public static final class Builder {
      private final String actionKey;

      // Input and output metadata are digested separately so that the input digest can be computed
      // once during the action cache check and reused when writing the entry (see
      // ActionCacheChecker.Token#getInputDigest). Because MetadataDigestUtils.fromMetadata is an
      // unordered sum, digesting the two maps separately and combining the results is bit-identical
      // to digesting a single combined map -- but only as long as their exec paths are disjoint,
      // which holds because an action cannot have an output among its own inputs. Note that the
      // per-map deduplication by exec path is load-bearing: an action's input set may contain
      // distinct Artifact objects sharing an exec path (see b/148692668).
      private final HashMap<PathFragment, FileArtifactValue> outputMetadataMap = new HashMap<>();
      @Nullable private HashMap<PathFragment, FileArtifactValue> inputMetadataMap;
      @Nullable private byte[] inputDigest;

      private final ImmutableMap<String, String> clientEnv;

      private final String actionExecutionSalt;

      // Discovered inputs.
      // Null if the action does not discover inputs.
      @Nullable private final ImmutableList.Builder<PathFragment> directDiscoveredInputPaths;
      @Nullable private final ImmutableList.Builder<PathFragment> schedulingDepDiscoveredInputPaths;
      private boolean prunedInputs = false;

      private final ImmutableMap.Builder<PathFragment, FileArtifactValue> outputFileMetadata =
          ImmutableMap.builder();
      private final ImmutableMap.Builder<PathFragment, SerializableTreeArtifactValue>
          outputTreeMetadata = ImmutableMap.builder();

      private final ImmutableList.Builder<PathFragment> proxyOutputs = ImmutableList.builder();

      // Settings that affect the outcome of an action but aren't captured in the file metadata.
      private final OutputPermissions outputPermissions;
      private final boolean useArchivedTreeArtifacts;

      /**
       * Creates a new builder.
       *
       * @param discoversInputs whether the action discovers inputs.
       * @param outputPermissions the requested output permissions.
       * @param useArchivedTreeArtifacts whether archived tree artifacts are enabled.
       */
      public Builder(
          String actionKey,
          boolean discoversInputs,
          ImmutableMap<String, String> clientEnv,
          String actionExecutionSalt,
          OutputPermissions outputPermissions,
          boolean useArchivedTreeArtifacts) {
        this.actionKey = actionKey;
        this.clientEnv = clientEnv;
        this.actionExecutionSalt = actionExecutionSalt;
        this.directDiscoveredInputPaths = discoversInputs ? ImmutableList.builder() : null;
        this.schedulingDepDiscoveredInputPaths = discoversInputs ? ImmutableList.builder() : null;
        this.outputPermissions = outputPermissions;
        this.useArchivedTreeArtifacts = useArchivedTreeArtifacts;
      }

      /** Adds metadata of an input file without recording its exec path as discovered. */
      @CanIgnoreReturnValue
      public Builder addInputFile(Artifact artifact, FileArtifactValue metadata) {
        checkState(
            inputDigest == null,
            "Cannot add input files when input digest is already set or computed");
        if (inputMetadataMap == null) {
          inputMetadataMap = new HashMap<>();
        }
        inputMetadataMap.put(artifact.getExecPath(), metadata);
        return this;
      }

      /**
       * Adds metadata of a discovered input file and records its exec path, optionally tagging it
       * as beneath the action's scheduling dependencies.
       */
      @CanIgnoreReturnValue
      public Builder addDiscoveredInputFile(
          Artifact artifact, FileArtifactValue metadata, boolean isSchedulingDep) {
        checkState(
            directDiscoveredInputPaths != null,
            "Cannot add discovered input files for an action that does not discover inputs");
        addInputFile(artifact, metadata);
        PathFragment execPath = artifact.getExecPath();
        if (isSchedulingDep) {
          schedulingDepDiscoveredInputPaths.add(execPath);
        } else {
          directDiscoveredInputPaths.add(execPath);
        }
        return this;
      }

      /**
       * Sets a precomputed digest of the action's input metadata, as returned by {@link
       * #getInputDigest} on an equivalent builder.
       *
       * <p>The array is defensively copied, so the caller may retain and reuse it.
       */
      @CanIgnoreReturnValue
      public Builder setInputDigest(byte[] inputDigest) {
        requireNonNull(inputDigest, "inputDigest");
        checkState(
            directDiscoveredInputPaths == null,
            "Cannot set input digest for an action that discovers inputs");
        checkState(
            this.inputDigest == null && (inputMetadataMap == null || inputMetadataMap.isEmpty()),
            "Input digest already set or input files already added");
        this.inputDigest = inputDigest.clone();
        return this;
      }

      /**
       * Returns the digest of the input metadata added so far, computing and caching it if
       * necessary.
       *
       * <p>Calling this freezes the input side of the builder: subsequent calls to {@link
       * #addInputFile} will fail. The returned array is a copy and is safe to retain.
       */
      public byte[] getInputDigest() {
        return inputDigest().clone();
      }

      /**
       * Returns the cached input digest, computing it on first use.
       *
       * <p>The returned array is owned by this builder. Callers must not mutate it, and must not
       * let {@link DigestUtils#combineUnordered} clobber it.
       */
      private byte[] inputDigest() {
        if (inputDigest == null) {
          inputDigest =
              MetadataDigestUtils.fromMetadata(
                  inputMetadataMap != null ? inputMetadataMap : ImmutableMap.of());
        }
        return inputDigest;
      }

      /** Adds an output file. */
      @CanIgnoreReturnValue
      public Builder addOutputFile(Artifact output, FileArtifactValue metadata) {
        return addOutputFile(output, metadata, /* saveFileMetadata= */ false);
      }

      /** Adds an output file. */
      @CanIgnoreReturnValue
      public Builder addOutputFile(
          Artifact output, FileArtifactValue metadata, boolean saveFileMetadata) {
        checkArgument(
            !output.isTreeArtifact() && !output.isChildOfDeclaredDirectory(),
            "Must use addOutputTree to save tree artifacts and their children: %s",
            output);
        PathFragment execPath = output.getExecPath();
        // Only save remote and proxy file metadata.
        if (saveFileMetadata) {
          if (metadata.isRemote()) {
            outputFileMetadata.put(execPath, metadata);
          } else if (metadata instanceof ProxyFileArtifactValue) {
            proxyOutputs.add(execPath);
          }
        }
        // Hash constant-metadata outputs with the constant sentinel so content changes do not
        // invalidate the entry, while preserving any real remote/proxy metadata saved above.
        outputMetadataMap.put(
            execPath, output.isConstantMetadata() ? ConstantMetadataValue.INSTANCE : metadata);
        return this;
      }

      /** Adds an output tree. */
      @CanIgnoreReturnValue
      public Builder addOutputTree(TreeArtifact output, TreeArtifactValue metadata) {
        return addOutputTree(output, metadata, /* saveTreeMetadata= */ false);
      }

      /** Adds an output tree. */
      @CanIgnoreReturnValue
      public Builder addOutputTree(
          TreeArtifact output, TreeArtifactValue metadata, boolean saveTreeMetadata) {
        PathFragment execPath = output.getExecPath();
        if (saveTreeMetadata) {
          if (!metadata.getChildValues().isEmpty()
              && metadata.getChildValues().values().stream()
                  .allMatch(ProxyFileArtifactValue.class::isInstance)) {
            proxyOutputs.add(execPath);
          } else {
            outputTreeMetadata.put(execPath, SerializableTreeArtifactValue.create(metadata));
          }
        }
        outputMetadataMap.put(execPath, metadata.getMetadata());
        return this;
      }

      @CanIgnoreReturnValue
      public Builder setPrunedInputs(boolean prunedInputs) {
        this.prunedInputs = prunedInputs;
        return this;
      }

      public Entry build() {
        byte[] outputDigest = MetadataDigestUtils.fromMetadata(outputMetadataMap);
        byte[] inDigest = inputDigest();
        // combineUnordered() clobbers whichever argument is at least as long as the other. It must
        // not clobber the cached input digest, both because build() may be called more than once
        // and because the digest is computed once per action and reused. outputDigest is freshly
        // allocated here, so clobbering it is safe and avoids an allocation; in the rare case that
        // it is the shorter of the two (an empty metadata map digests to a single byte), combine
        // into a copy of the input digest instead.
        byte[] combinedMetadataDigest =
            outputDigest.length >= inDigest.length
                ? DigestUtils.combineUnordered(outputDigest, inDigest)
                : DigestUtils.combineUnordered(inDigest.clone(), outputDigest);

        return new Entry(
            computeDigest(
                actionKey,
                directDiscoveredInputPaths != null,
                combinedMetadataDigest,
                clientEnv,
                actionExecutionSalt,
                outputPermissions,
                useArchivedTreeArtifacts),
            directDiscoveredInputPaths != null ? directDiscoveredInputPaths.build() : null,
            schedulingDepDiscoveredInputPaths != null
                ? schedulingDepDiscoveredInputPaths.build()
                : null,
            prunedInputs,
            outputFileMetadata.buildOrThrow(),
            outputTreeMetadata.buildOrThrow(),
            proxyOutputs.build());
      }

      private static byte[] computeDigest(
          String actionKey,
          boolean discoversInputs,
          byte[] metadataDigest,
          Map<String, String> clientEnv,
          String actionExecutionSalt,
          OutputPermissions outputPermissions,
          boolean useArchivedTreeArtifacts) {
        Fingerprint fp = new Fingerprint();
        fp.addString(actionKey);
        fp.addBoolean(discoversInputs);
        fp.addBytes(metadataDigest);
        fp.addBytes(computeMapDigest(clientEnv));
        fp.addString(actionExecutionSalt);
        fp.addInt(outputPermissions.getPermissionsMode());
        fp.addBoolean(useArchivedTreeArtifacts);
        return fp.digestAndReset();
      }

      private static byte[] computeMapDigest(Map<String, String> map) {
        if (map.isEmpty()) {
          return EMPTY_DIGEST;
        }
        // Reuse Fingerprint and scratch buffer to avoid per-entry allocations.
        Fingerprint fp = new Fingerprint();
        byte[] result = new byte[fp.getDigestLength()];
        byte[] scratch = new byte[result.length];
        for (Map.Entry<String, String> entry : map.entrySet()) {
          fp.addString(entry.getKey());
          fp.addString(entry.getValue());
          fp.digestAndReset(scratch, 0, scratch.length);
          result = DigestUtils.combineUnordered(result, scratch);
        }
        return result;
      }
    }
  }

  /**
   * Give persistent cache implementations a notification to write to disk.
   *
   * @return size in bytes of the serialized cache.
   */
  long save() throws IOException;

  /** Clear the action cache, closing all opened file handle. */
  void clear();

  /**
   * Returns an {@link ActionCache} with the same backing directory, but whose contents may have
   * been garbage collected.
   *
   * <p>May be safely interrupted. Upon interruption, this instance, including its backing
   * directory, remains valid. Otherwise, the return value may be the current instance or a
   * different one, depending on whether garbage collection was deemed necessary. If a different
   * instance is returned, the current instance must not be used further. Thus, safe usage of this
   * method looks like {@code actionCache = actionCache.trim(threshold, maxAge)}.
   *
   * @param threshold the fraction of stale entries required to trigger garbage collection
   * @param maxAge the age at which entries are considered stale
   * @return either the current instance, or a fresh instance that replaces it
   * @throws IOException if an I/O error occurs
   * @throws InterruptedException in case of interruption
   */
  ActionCache trim(float threshold, Duration maxAge) throws IOException, InterruptedException;

  /** Dumps the action cache into a human-readable format. */
  void dump(PrintStream out);

  /** The number of entries in the cache. */
  int size();

  /** Accounts one cache hit. */
  void accountHit();

  /** Accounts one cache miss for the given reason. */
  void accountMiss(MissReason reason);

  /**
   * Populates the given builder with statistics.
   *
   * <p>The extracted values are not guaranteed to be a consistent snapshot of the metrics tracked
   * by the action cache. Therefore, even if it is safe to call this function at any point in time,
   * this should only be called once there are no actions running.
   */
  void mergeIntoActionCacheStatistics(ActionCacheStatistics.Builder builder);

  /** Resets the current statistics to zero. */
  void resetStatistics();

  /** Duration it took to load the action cache. Might be null if not loaded in this invocation. */
  @Nullable
  default Duration getLoadTime() {
    return null;
  }
}
